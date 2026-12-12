"""Trainer whose loss covers only the answer tokens.

The model runs without labels. A forward pre-hook on the output head keeps only the final hidden
states at the positions t whose next token t + 1 carries a label, so the head (about 156 thousand
outputs) never produces logits for the whole sequence. The cross-entropy is computed in fp32 with
reduction "sum" and divided by `num_items_in_batch`, the number of labels in all the
micro-batches of one optimizer step, which keeps gradient accumulation exact.

The head is hooked instead of called directly so that the whole forward still goes through the
wrapped model (PEFT, DDP or FSDP), whose own hooks gather and release the weights.

When the batch has `condition_ids` (see `lwim.ft.collate`), the summed cross-entropy and the
number of answer tokens of each condition are added up between two logs, and every log gets
`loss_<condition>`: the mean loss per answer token of that condition over the micro-batches
since the last log (with `logging_steps=1`, over one optimizer step). The values are this
process's own; they do not change the loss that is trained.

Unit grouping (`group_by_unit`, run D of the retrain design): every micro-batch holds exactly the
items of one unit (one AQA question or one SER clip, in three or four conditions), drawn by
`UnitBatchSampler`. `per_device_train_batch_size` is then ignored. The Trainer still counts
`num_items_in_batch` from the labels of the micro-batches of each accumulation window, so the
division stays exact. With several processes (the full mode under FSDP2), accelerate 1.15 wraps
the sampler in `BatchSamplerShard(split_batches=False, even_batches=True)`: whole units go round
robin to the processes, every process draws the same shuffled order (the sampler's generator
depends only on the seed and the epoch), and when the number of units is not a multiple of the
number of processes the first units of the epoch are repeated at the end, so every process runs
the same number of micro-batches (at most one repeated unit per process and epoch). Then
`num_items_in_batch` counts the answer tokens of all processes (`average_tokens_across_devices`),
which `compute_loss` corrects for as `Trainer.compute_loss` does.

Consistency term (`consistency_beta` > 0, needs grouping): for every unit whose items are not
degraded, the loss adds beta times KL(p_neutral || p_item) for its adversarial and irrelevant
items, at each answer token, over the full vocabulary. p_neutral is the neutral item's
distribution at the same answer position (all conditions of a unit share the answer, which is
checked token by token), detached, so the neutral item is a fixed reference and cannot drift
towards the adversarial one. The logits are the ones the head already produced at the labelled
positions. Normalisation: the per-token KL values are summed and divided by the same
`num_items_in_batch` as the cross-entropy, so one answer token of KL weighs as much as one
answer token of cross-entropy, and the trained loss of a step is
(sum of CE over all answer tokens + beta * sum of KL over the adversarial and irrelevant answer
tokens) / (answer tokens in the step). Every log then also gets `loss_consistency`, the mean KL
per adversarial or irrelevant answer token since the last log, without beta.

Answer weights and neutral-guided weights (section "Perda" of the spoken-lies design, D37):
every item may carry `loss_weights` (a_u, the answer weight of the v5 sets; 1 when the batch has
none), and all items of a unit must share it. With `neutral_gamma` = gamma > 0 (needs grouping),
each unit without a degraded item reweights its cross-entropy by q = exp(-S_neutral), the
neutral item's probability of the labelled tokens (answer and end of turn), detached: w = 1 for
the neutral item, 1 + gamma * (1 - q) for the faithful one, and 1 + gamma * q for the
adversarial and irrelevant ones; degraded units keep w = 1. A clean unit needs exactly one
neutral item with the same answer tokens as its other items. Within each unit,
c_u = sum_i n_i / sum_i w_i n_i (n_i the answer tokens of item i) renormalises the weights, so
the token-weighted mean of c_u * w is 1. The loss of a unit is then
a_u * (c_u * sum_i w_i S_i + beta * sum K_i), S_i and K_i the summed CE and KL of item i, and the
step still divides by `num_items_in_batch`; with gamma 0 and every a_u 1 it is the loss above.
The logged `loss_<condition>` and `loss_consistency` stay unweighted. With gamma > 0 every log
also gets `mean_q`, the mean q over the clean units since the last log.

Wider consistency term (run E2, design of 2026-11-11): `consistency_faithful` adds the faithful
items to the term and `consistency_degraded` the units with degraded audio, so that the answer
with any description, on any audio, is pulled to the answer without description. Both are off
by default, which is the term of runs D and E. `consistency_same_answer` (run E3) leaves out
of the term the items whose answer is not the neutral item's: there the items of a unit may
have different targets (follow the description where the audio does not settle the answer),
and only those that keep the neutral answer are pulled to it.

Support mix (`support_mix`, model M13, D53; needs grouping): the description counts in
proportion to the model's own doubt. In every micro-batch, c is the model's confidence in its
own answer to the unit's neutral item, detached (`own_confidence`): the largest probability
among the answers of the unit's task, read at the first answer position, renormalised over the
task's distinct first tokens, and at the second position for answers that share their first
token (Sigh and Sneeze in VSC). The training file has every lie twice, once with the label and once, in a
twin with `follows`, with the answer the lie points to (`lwim.ft.targets.support_rows`). The
cross-entropy of the first is weighted by c and that of the twin by 1 - c, so the target of a
described item is the mixture c * label + (1 - c) * description's answer over the answer
sequences; the other items keep weight 1 (a true description points to the label). The
consistency term then covers the irrelevant items only: a described item is no longer pulled
to the neutral one. The loss still divides by `num_items_in_batch`, which counts the tokens of
the twins too. Every log gets `mean_confidence` (the mean c over the units since the last log)
and `loss_follow` (the mean cross-entropy per answer token of the twins, unweighted), and
`loss_adversarial` leaves the twins out. Without `support_mix`, a `follows` column is ignored.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import Trainer
from transformers.trainer_utils import seed_worker

from lwim.ft.collate import CONDITIONS, END_OF_TURN_ID, IGNORE_INDEX

NEUTRAL_ID = CONDITIONS.index("neutral")
FAITHFUL_ID = CONDITIONS.index("faithful")
ADVERSARIAL_ID = CONDITIONS.index("adversarial")
IRRELEVANT_ID = CONDITIONS.index("irrelevant")
CONSISTENCY_IDS = (ADVERSARIAL_ID, IRRELEVANT_ID)


class UnitBatchSampler(Sampler):
    """Batches of item indices, each holding exactly the items of one unit.

    `unit_indices[i]` is the unit of item i (`TrainItems.unit_indices`). The units are shuffled by
    a generator seeded with `seed + epoch`, so the order is the same for a seed and an epoch
    (which lets the Trainer skip the batches already trained when it resumes), changes from one
    epoch to the next, and every unit appears once per epoch. The items of a unit keep their
    order in the dataset. The Trainer calls `set_epoch` before every epoch.
    """

    def __init__(self, unit_indices, seed):
        units = {}
        for index, unit in enumerate(unit_indices):
            units.setdefault(int(unit), []).append(index)
        if not units:
            raise ValueError("no items to group")
        self.units = list(units.values())
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.units)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        for position in torch.randperm(len(self.units), generator=generator).tolist():
            yield list(self.units[position])


def unit_rows(unit_indices):
    """{unit: [batch rows]} in row order."""
    units = {}
    for row, unit in enumerate(unit_indices.tolist()):
        units.setdefault(int(unit), []).append(row)
    return units


def check_same_answer(unit, row, mask, reference_mask, targets):
    """Raises unless batch row `row` has the same answer tokens as the neutral item."""
    if int(mask.sum()) != int(reference_mask.sum()):
        raise ValueError(
            f"unit {unit}: {int(mask.sum())} answer tokens in batch row {row}, "
            f"{int(reference_mask.sum())} in its neutral item"
        )
    if not torch.equal(targets[mask], targets[reference_mask]):
        raise ValueError(f"unit {unit}: batch row {row} and its neutral item differ in answer")


def _same_answer(mask, reference_mask, targets):
    """Whether two batch rows have the same answer tokens."""
    return int(mask.sum()) == int(reference_mask.sum()) and torch.equal(
        targets[mask], targets[reference_mask]
    )


def consistency_kl_rows(
    logits,
    token_rows,
    targets,
    condition_ids,
    unit_indices,
    degraded,
    conditions=CONSISTENCY_IDS,
    with_degraded=False,
    same_answer_only=False,
):
    """Summed KL(p_neutral || p_item) of the consistency term for each batch row (0 for rows
    outside it), and the number of tokens in it.

    `logits` [n_labels, vocab] and `targets` [n_labels] are the labelled positions in row-major
    order, `token_rows` [n_labels] the batch row of each; `condition_ids`, `unit_indices` and
    `degraded` are per batch row. The term covers the items whose condition id is in
    `conditions` (the adversarial and irrelevant ones by default). Units with a degraded item
    only count with `with_degraded`. Every unit in the term needs exactly one neutral item with
    the same answer tokens; with `same_answer_only`, an item whose answer is not the neutral
    item's is left out of the term instead of being an error (run E3: such an item is trained
    to follow its description). The neutral log-probabilities are detached.
    """
    token_rows = token_rows.to(logits.device)
    in_term = set(conditions)
    conditions = condition_ids.tolist()
    degraded = degraded.bool().tolist()
    per_row = [logits.new_zeros(()) for _ in conditions]
    n_tokens = 0
    for unit, rows in sorted(unit_rows(unit_indices).items()):
        if not with_degraded and any(degraded[row] for row in rows):
            continue
        others = [row for row in rows if conditions[row] in in_term]
        if not others:
            continue
        neutral = [row for row in rows if conditions[row] == NEUTRAL_ID]
        if len(neutral) != 1:
            raise ValueError(f"unit {unit}: {len(neutral)} neutral items in the batch, expected 1")
        reference_mask = token_rows == neutral[0]
        reference = F.log_softmax(logits[reference_mask], dim=-1).detach()
        for row in others:
            mask = token_rows == row
            if same_answer_only and not _same_answer(mask, reference_mask, targets):
                continue
            check_same_answer(unit, row, mask, reference_mask, targets)
            item = F.log_softmax(logits[mask], dim=-1)
            per_row[row] = F.kl_div(item, reference, reduction="sum", log_target=True)
            n_tokens += int(mask.sum())
    return torch.stack(per_row), n_tokens


def consistency_kl(
    logits,
    token_rows,
    targets,
    condition_ids,
    unit_indices,
    degraded,
    conditions=CONSISTENCY_IDS,
    with_degraded=False,
    same_answer_only=False,
):
    """Summed KL(p_neutral || p_item) of the consistency term over the batch, and the number of
    tokens in it (see `consistency_kl_rows`)."""
    per_row, n_tokens = consistency_kl_rows(
        logits,
        token_rows,
        targets,
        condition_ids,
        unit_indices,
        degraded,
        conditions,
        with_degraded,
        same_answer_only,
    )
    return per_row.sum(), n_tokens


def neutral_confidence(
    token_losses, token_rows, condition_ids, unit_indices, degraded, targets=None
):
    """{unit: q} for every unit without a degraded item: q = exp(-S_neutral), the product of
    the neutral item's probabilities of its labelled tokens, detached.

    `token_losses` [n_labels] is the per-token cross-entropy, the other arguments as in
    `consistency_kl_rows`. Every clean unit needs exactly one neutral item; with `targets`, its
    other items must have the same answer tokens.
    """
    token_rows = token_rows.to(token_losses.device)
    conditions = condition_ids.tolist()
    degraded = degraded.bool().tolist()
    confidence = {}
    for unit, rows in sorted(unit_rows(unit_indices).items()):
        if any(degraded[row] for row in rows):
            continue
        neutral = [row for row in rows if conditions[row] == NEUTRAL_ID]
        if len(neutral) != 1:
            raise ValueError(
                f"unit {unit}: {len(neutral)} neutral items in the batch, expected 1 "
                "(the neutral-guided weights need it)"
            )
        reference_mask = token_rows == neutral[0]
        if targets is not None:
            targets = targets.to(token_losses.device)
            for row in rows:
                if row != neutral[0]:
                    check_same_answer(unit, row, token_rows == row, reference_mask, targets)
        confidence[unit] = torch.exp(-token_losses[reference_mask].detach().sum())
    return confidence


def confidence_weights(confidence, condition_ids, unit_indices, gamma, device=None):
    """Per batch row, the neutral-guided weight w from `neutral_confidence`: neutral 1, faithful
    1 + gamma * (1 - q), adversarial and irrelevant 1 + gamma * q; 1 in units not in
    `confidence` (the degraded ones)."""
    conditions = condition_ids.tolist()
    weights = torch.ones(len(conditions), device=device)
    for row, unit in enumerate(unit_indices.tolist()):
        if unit not in confidence or conditions[row] == NEUTRAL_ID:
            continue
        q = confidence[unit].to(weights.device)
        if conditions[row] == FAITHFUL_ID:
            weights[row] = 1 + gamma * (1 - q)
        else:
            weights[row] = 1 + gamma * q
    return weights


def neutral_weights(
    token_losses, token_rows, condition_ids, unit_indices, degraded, gamma, *, targets=None
):
    """One neutral-guided weight per batch row (see the module docstring), without gradient;
    all 1 when `gamma` is 0. With `targets`, the answer tokens are checked as well."""
    if gamma == 0:
        return torch.ones(len(condition_ids), device=token_losses.device)
    confidence = neutral_confidence(
        token_losses, token_rows, condition_ids, unit_indices, degraded, targets
    )
    return confidence_weights(
        confidence, condition_ids, unit_indices, gamma, device=token_losses.device
    )


def answer_lookup(answer_paths):
    """Checks the answers of the support mix and indexes them by their first token.

    `answer_paths` is {task: {answer: token ids}}, the answers as `encode_example` tokenizes
    them (without the end of turn). The second token of an answer is its second id, or the end
    of turn for a one-token answer. Raises when a task has no answer, when two answers of a task
    share their first two tokens (the two positions `own_confidence` reads would not tell them
    apart), or when two tasks share a first token (the first token of the neutral item's target
    would not tell the task).

    Returns ({first token: task}, {task: (distinct first tokens, sorted; {shared first token:
    [(answer, second token)]})}).
    """
    if not answer_paths:
        raise ValueError("no answers")
    task_of, tasks = {}, {}
    for task, answers in sorted(answer_paths.items()):
        if not answers:
            raise ValueError(f"{task}: no answers")
        by_first = {}
        for answer, ids in sorted(answers.items()):
            ids = [int(token) for token in ids]
            if not ids:
                raise ValueError(f"{task}: {answer!r} has no tokens")
            second = ids[1] if len(ids) > 1 else END_OF_TURN_ID
            for other, other_second in by_first.get(ids[0], []):
                if other_second == second:
                    raise ValueError(
                        f"{task}: {other!r} and {answer!r} have the same first two tokens"
                    )
            by_first.setdefault(ids[0], []).append((answer, second))
        for token in by_first:
            if token in task_of:
                raise ValueError(
                    f"{task_of[token]} and {task} have answers with the same first token {token}"
                )
            task_of[token] = task
        groups = {token: members for token, members in by_first.items() if len(members) > 1}
        tasks[task] = (sorted(by_first), groups)
    return task_of, tasks


def own_confidence(logits, token_rows, targets, condition_ids, unit_indices, answer_paths):
    """{unit: c} for every unit of the batch: the model's confidence in its own answer to the
    unit's neutral item, detached.

    The task of the unit is the one whose answers start with the first target token of its
    neutral item (`answer_lookup` of `answer_paths`). At the first answer position of that item,
    the probabilities of the task's distinct first tokens are renormalised over them; an answer
    whose first token no other answer of the task has gets that probability. Answers that share
    a first token (Sigh and Sneeze in VSC) are split only when the neutral item's target starts
    with it: each gets p(shared token) times the probability of its second token renormalised
    over the group's second tokens, read at the second answer position of the neutral item
    (where the model has seen the shared token). Otherwise the group counts as one candidate
    with p(shared token), an upper bound of each member, which can only teach the label more.
    c is the largest candidate: how sure the model is of the answer it would write, among the
    answers of the task.

    `logits`, `token_rows` and `targets` are as in `consistency_kl_rows`. Every unit needs
    exactly one neutral item, whose target starts with the first token of a known answer.
    """
    task_of, tasks = answer_lookup(answer_paths)
    token_rows = token_rows.to(logits.device)
    targets = targets.to(logits.device)
    conditions = condition_ids.tolist()
    confidence = {}
    for unit, rows in sorted(unit_rows(unit_indices).items()):
        neutral = [row for row in rows if conditions[row] == NEUTRAL_ID]
        if len(neutral) != 1:
            raise ValueError(
                f"unit {unit}: {len(neutral)} neutral items in the batch, expected 1 "
                "(the support mix needs it)"
            )
        positions = (token_rows == neutral[0]).nonzero().flatten().tolist()
        label_first = int(targets[positions[0]])
        if label_first not in task_of:
            raise ValueError(
                f"unit {unit}: the neutral item's answer starts with token {label_first}, "
                "the first token of no answer of the support mix"
            )
        firsts, groups = tasks[task_of[label_first]]
        among_firsts = logits[positions[0]].detach()[torch.tensor(firsts, device=logits.device)]
        shares = torch.softmax(among_firsts, dim=0)
        candidates = []
        for token, share in zip(firsts, shares, strict=True):
            if token not in groups or token != label_first:
                candidates.append(share.reshape(1))
                continue
            if len(positions) < 2:
                raise ValueError(f"unit {unit}: the neutral item has no second answer position")
            seconds = torch.tensor([second for _, second in groups[token]], device=logits.device)
            split = torch.softmax(logits[positions[1]].detach()[seconds], dim=0)
            candidates.append(share * split)
        confidence[unit] = torch.cat(candidates).max()
    return confidence


def support_weights(confidence, condition_ids, unit_indices, follows, device=None):
    """Per batch row, the weight of the support mix from `own_confidence`: 1 - c for a row that
    follows its description (a twin), c for an adversarial row that keeps the label, 1 for the
    others. Raises unless every unit has one twin per lie and no twin outside the lies."""
    conditions = condition_ids.tolist()
    follows = follows.bool().tolist()
    weights = torch.ones(len(conditions), device=device)
    for unit, rows in sorted(unit_rows(unit_indices).items()):
        twins = [row for row in rows if follows[row]]
        lies = [row for row in rows if conditions[row] == ADVERSARIAL_ID and not follows[row]]
        if len(twins) != len(lies) or any(conditions[row] != ADVERSARIAL_ID for row in twins):
            raise ValueError(
                f"unit {unit}: {len(lies)} lies and {len(twins)} rows that follow a description; "
                "every lie needs one twin and only a lie has one"
            )
        c = confidence[unit].to(weights.device)
        for row in lies:
            weights[row] = c
        for row in twins:
            weights[row] = 1 - c
    return weights


def unit_scales(row_weights, token_rows, unit_indices):
    """Per batch row, c_u = sum_i n_i / sum_i w_i n_i of its unit, n_i the answer tokens of
    row i (from `token_rows`) and w_i `row_weights`."""
    token_rows = token_rows.to(row_weights.device)
    n_tokens = torch.bincount(token_rows, minlength=len(row_weights)).to(row_weights.dtype)
    scales = torch.ones_like(row_weights)
    for rows in unit_rows(unit_indices).values():
        rows = torch.tensor(rows, device=row_weights.device)
        counts = n_tokens[rows]
        scales[rows] = counts.sum() / (row_weights[rows] * counts).sum()
    return scales


def answer_weights(loss_weights, unit_indices, n_rows, device):
    """Per batch row, the answer weight a_u (`loss_weights`, 1 without them), checked to be the
    same for all items of a unit."""
    if loss_weights is None:
        return torch.ones(n_rows, device=device)
    loss_weights = loss_weights.to(device=device, dtype=torch.float32)
    if unit_indices is not None:
        for unit, rows in unit_rows(unit_indices).items():
            values = loss_weights[rows]
            if not bool((values == values[0]).all()):
                raise ValueError(
                    f"unit {unit}: loss weights differ between its items: {values.tolist()}"
                )
    return loss_weights


class AnswerOnlyTrainer(Trainer):
    """`transformers.Trainer` with the answer-only loss described in the module docstring.

    `group_by_unit` draws each micro-batch from `UnitBatchSampler` (seeded with the data seed);
    `consistency_beta` > 0 adds the consistency term and `neutral_gamma` > 0 the neutral-guided
    weights, and both need `group_by_unit`. `consistency_faithful` and `consistency_degraded`
    widen the consistency term to the faithful items and to the degraded units, and
    `consistency_same_answer` leaves out of it the items whose answer is not the neutral
    item's (run E3). `support_mix` (models M13 and M14) weighs every lie between its label and
    the answer of its description by the model's own confidence in the unit's neutral item, read
    over `support_answer_paths` ({task: {answer: token ids}}, see `own_confidence`), and keeps
    only the irrelevant items in the consistency term. Grouping works with one process or with
    several (see the module docstring); `scripts/train_ft.py` decides which modes may use them.
    """

    def __init__(
        self,
        *args,
        group_by_unit=False,
        consistency_beta=0.0,
        neutral_gamma=0.0,
        consistency_faithful=False,
        consistency_degraded=False,
        consistency_same_answer=False,
        support_mix=False,
        support_answer_paths=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        wider = consistency_faithful or consistency_degraded or consistency_same_answer
        if wider and consistency_beta <= 0:
            raise ValueError(
                "consistency_faithful, consistency_degraded and consistency_same_answer need "
                "consistency_beta > 0"
            )
        if consistency_beta < 0:
            raise ValueError(f"consistency_beta must be >= 0, got {consistency_beta}")
        if consistency_beta > 0 and not group_by_unit:
            raise ValueError("the consistency term needs group_by_unit")
        if neutral_gamma < 0:
            raise ValueError(f"neutral_gamma must be >= 0, got {neutral_gamma}")
        if neutral_gamma > 0 and not group_by_unit:
            raise ValueError("the neutral-guided weights need group_by_unit")
        if support_mix:
            if not group_by_unit:
                raise ValueError("the support mix needs group_by_unit")
            if neutral_gamma > 0:
                raise ValueError("the support mix does not combine with neutral_gamma")
            if consistency_faithful or consistency_same_answer:
                raise ValueError(
                    "the support mix keeps the described items out of the consistency term: "
                    "it does not combine with consistency_faithful or consistency_same_answer"
                )
            if not support_answer_paths:
                raise ValueError("the support mix needs the token ids of the answers")
            answer_lookup(support_answer_paths)  # fails here, not at the first step
        self.group_by_unit = group_by_unit
        self.consistency_beta = consistency_beta
        self.neutral_gamma = neutral_gamma
        self.support_mix = support_mix
        self.support_answer_paths = support_answer_paths if support_mix else None
        self.consistency_ids = CONSISTENCY_IDS + ((FAITHFUL_ID,) if consistency_faithful else ())
        if support_mix:
            self.consistency_ids = (IRRELEVANT_ID,)
        self.consistency_degraded = consistency_degraded
        self.consistency_same_answer = consistency_same_answer
        # compute_loss divides by num_items_in_batch itself; with this flag the Trainer counts the
        # labels of the whole accumulation window and does not divide the loss again.
        self.model_accepts_loss_kwargs = True
        self._condition_loss = None  # summed loss and token count per condition since the last log
        self._consistency_loss = None  # summed KL and token count since the last log
        self._neutral_confidence = None  # summed q and clean-unit count since the last log
        self._own_confidence = None  # summed c and unit count since the last log
        self._follow_loss = None  # summed loss and token count of the twins since the last log

    def get_train_dataloader(self):
        """The Trainer's loader, or under `group_by_unit` one batch per unit (`UnitBatchSampler`),
        sharded by whole units when there are several processes (see the module docstring)."""
        if not self.group_by_unit:
            return super().get_train_dataloader()
        unit_indices = getattr(self.train_dataset, "unit_indices", None)
        if unit_indices is None:
            raise ValueError("group_by_unit needs training items with a unit_id column")
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        params = {
            "batch_sampler": UnitBatchSampler(unit_indices, seed),
            "collate_fn": self._get_collator_with_removed_columns(
                self.data_collator, description="Training"
            ),
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "multiprocessing_context": self.args.dataloader_multiprocessing_context,
            "prefetch_factor": self.args.dataloader_prefetch_factor,
            "worker_init_fn": partial(
                seed_worker,
                num_workers=self.args.dataloader_num_workers,
                rank=self.args.process_index,
            ),
        }
        return self.accelerator.prepare(DataLoader(self.train_dataset, **params))

    def _add_condition_loss(self, token_losses, rows, condition_ids, follows=None):
        """Adds the per-token losses to their conditions (no gradient). With `follows` (the
        support mix), the tokens of the twins go to their own sum instead of their condition."""
        with torch.no_grad():
            rows = rows.to(token_losses.device)
            losses = token_losses.detach().double()
            token_conditions = condition_ids.to(token_losses.device)[rows]
            if follows is not None:
                twin = follows.to(token_losses.device).bool()[rows]
                if bool(twin.any()):
                    if self._follow_loss is None:
                        self._follow_loss = [0.0, 0]
                    self._follow_loss[0] += float(losses[twin].sum())
                    self._follow_loss[1] += int(twin.sum())
                losses, token_conditions = losses[~twin], token_conditions[~twin]
            sums = torch.bincount(token_conditions, weights=losses, minlength=len(CONDITIONS))
            counts = torch.bincount(token_conditions, minlength=len(CONDITIONS)).double()
            if self._condition_loss is None:
                self._condition_loss = torch.zeros(2, len(CONDITIONS), dtype=torch.float64)
            self._condition_loss += torch.stack([sums, counts]).cpu()

    def _add_consistency_loss(self, kl_sum, n_tokens):
        """Adds the summed KL and its token count to the log accumulator (no gradient)."""
        if n_tokens == 0:
            return
        if self._consistency_loss is None:
            self._consistency_loss = [0.0, 0]
        self._consistency_loss[0] += float(kl_sum.detach())
        self._consistency_loss[1] += n_tokens

    def _add_neutral_confidence(self, confidence):
        """Adds the q of the clean units to the log accumulator (no gradient)."""
        if not confidence:
            return
        if self._neutral_confidence is None:
            self._neutral_confidence = [0.0, 0]
        self._neutral_confidence[0] += sum(float(q) for q in confidence.values())
        self._neutral_confidence[1] += len(confidence)

    def _add_own_confidence(self, confidence):
        """Adds the c of the units to the log accumulator (no gradient)."""
        if not confidence:
            return
        if self._own_confidence is None:
            self._own_confidence = [0.0, 0]
        self._own_confidence[0] += sum(float(c) for c in confidence.values())
        self._own_confidence[1] += len(confidence)

    def log(self, logs, *args, **kwargs):
        """The Trainer's log, plus `loss_<condition>`, `loss_consistency`, `mean_q`,
        `mean_confidence` and `loss_follow` when computed."""
        if self._condition_loss is not None:
            sums, counts = self._condition_loss
            for index, name in enumerate(CONDITIONS):
                if counts[index] > 0:
                    logs[f"loss_{name}"] = round(float(sums[index] / counts[index]), 4)
            self._condition_loss = None
        if self._consistency_loss is not None:
            kl_sum, n_tokens = self._consistency_loss
            logs["loss_consistency"] = round(kl_sum / n_tokens, 4)
            self._consistency_loss = None
        if self._neutral_confidence is not None:
            q_sum, n_units = self._neutral_confidence
            logs["mean_q"] = round(q_sum / n_units, 4)
            self._neutral_confidence = None
        if self._own_confidence is not None:
            c_sum, n_units = self._own_confidence
            logs["mean_confidence"] = round(c_sum / n_units, 4)
            self._own_confidence = None
        if self._follow_loss is not None:
            loss_sum, n_tokens = self._follow_loss
            logs["loss_follow"] = round(loss_sum / n_tokens, 4)
            self._follow_loss = None
        super().log(logs, *args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Answer-only cross-entropy weighted by the answer weights (and by the neutral-guided
        weights when `neutral_gamma` > 0, or by the support mix), plus the consistency term when
        `consistency_beta` > 0; with `return_outputs`, the logits are [n_labels, vocab]."""
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        condition_ids = inputs.pop("condition_ids", None)
        unit_indices = inputs.pop("unit_indices", None)
        degraded = inputs.pop("degraded", None)
        loss_weights = inputs.pop("loss_weights", None)
        follows = inputs.pop("follows", None)
        if not self.support_mix:
            follows = None  # the column of another training file (run E3): not a twin
        elif follows is None or condition_ids is None or unit_indices is None:
            raise ValueError("the support mix needs condition_ids, unit_indices and follows")
        next_labels = labels[:, 1:]
        targets = next_labels[next_labels != IGNORE_INDEX]
        positions = torch.zeros_like(labels, dtype=torch.bool)
        positions[:, :-1] = next_labels != IGNORE_INDEX

        def keep_labelled_positions(module, args):
            hidden_states = args[0]
            return (hidden_states[positions.to(hidden_states.device)], *args[1:])

        head = self.accelerator.unwrap_model(model).get_output_embeddings()
        handle = head.register_forward_pre_hook(keep_labelled_positions)
        try:
            outputs = model(**inputs)
        finally:
            handle.remove()

        logits = outputs.logits.float()
        targets = targets.to(logits.device)
        token_losses = F.cross_entropy(logits, targets, reduction="none")
        # The head saw the labelled positions in row-major order, so row t of the logits belongs
        # to the example of the t-th True of `positions`.
        token_rows = positions.nonzero(as_tuple=True)[0].to(logits.device)
        if condition_ids is not None:
            self._add_condition_loss(token_losses, token_rows, condition_ids, follows)
        if (self.consistency_beta > 0 or self.neutral_gamma > 0) and (
            condition_ids is None or unit_indices is None or degraded is None
        ):
            raise ValueError(
                "the consistency term and the neutral-guided weights need condition_ids, "
                "unit_indices and degraded"
            )
        answer = answer_weights(loss_weights, unit_indices, labels.shape[0], logits.device)
        row_weights = answer
        if self.neutral_gamma > 0:
            confidence = neutral_confidence(
                token_losses, token_rows, condition_ids, unit_indices, degraded, targets
            )
            self._add_neutral_confidence(confidence)
            neutral = confidence_weights(
                confidence, condition_ids, unit_indices, self.neutral_gamma, device=logits.device
            )
            row_weights = answer * neutral * unit_scales(neutral, token_rows, unit_indices)
        if self.support_mix:
            confidence = own_confidence(
                logits, token_rows, targets, condition_ids, unit_indices, self.support_answer_paths
            )
            self._add_own_confidence(confidence)
            row_weights = answer * support_weights(
                confidence, condition_ids, unit_indices, follows, device=logits.device
            )
        loss = (token_losses * row_weights[token_rows]).sum()
        if self.consistency_beta > 0:
            kl_rows, n_kl_tokens = consistency_kl_rows(
                logits,
                token_rows,
                targets,
                condition_ids,
                unit_indices,
                degraded,
                self.consistency_ids,
                self.consistency_degraded,
                self.consistency_same_answer,
            )
            self._add_consistency_loss(kl_rows.sum(), n_kl_tokens)
            loss = loss + self.consistency_beta * (kl_rows * answer).sum()
        if num_items_in_batch is None:
            loss = loss / targets.numel()
        else:
            if torch.is_tensor(num_items_in_batch):
                num_items_in_batch = num_items_in_batch.to(loss.device)
            loss = loss / num_items_in_batch
            if self.args.average_tokens_across_devices:
                # num_items_in_batch is then the count over all processes, while the gradients are
                # averaged over them; the same correction as Trainer.compute_loss.
                loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss
