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
`UnitBatchSampler`. `per_device_train_batch_size` is then ignored, and only one process is
supported. The Trainer still counts `num_items_in_batch` from the labels of the micro-batches of
each accumulation window, so the division stays exact.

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
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import Trainer
from transformers.trainer_utils import seed_worker

from lwim.ft.collate import CONDITIONS, IGNORE_INDEX

NEUTRAL_ID = CONDITIONS.index("neutral")
CONSISTENCY_IDS = (CONDITIONS.index("adversarial"), CONDITIONS.index("irrelevant"))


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


def consistency_kl(logits, token_rows, targets, condition_ids, unit_indices, degraded):
    """Summed KL(p_neutral || p_item) of the consistency term, and the number of tokens in it.

    `logits` [n_labels, vocab] and `targets` [n_labels] are the labelled positions in row-major
    order, `token_rows` [n_labels] the batch row of each; `condition_ids`, `unit_indices` and
    `degraded` are per batch row. Only units without a degraded item count. Every such unit
    with an adversarial or irrelevant item needs exactly one neutral item with the same answer
    tokens. The neutral log-probabilities are detached.
    """
    token_rows = token_rows.to(logits.device)
    conditions = condition_ids.tolist()
    units = unit_indices.tolist()
    degraded = degraded.bool().tolist()
    total = logits.new_zeros(())
    n_tokens = 0
    for unit in sorted(set(units)):
        rows = [row for row, row_unit in enumerate(units) if row_unit == unit]
        if any(degraded[row] for row in rows):
            continue
        others = [row for row in rows if conditions[row] in CONSISTENCY_IDS]
        if not others:
            continue
        neutral = [row for row in rows if conditions[row] == NEUTRAL_ID]
        if len(neutral) != 1:
            raise ValueError(f"unit {unit}: {len(neutral)} neutral items in the batch, expected 1")
        reference_mask = token_rows == neutral[0]
        reference = F.log_softmax(logits[reference_mask], dim=-1).detach()
        for row in others:
            mask = token_rows == row
            if int(mask.sum()) != int(reference_mask.sum()):
                raise ValueError(
                    f"unit {unit}: {int(mask.sum())} answer tokens in batch row {row}, "
                    f"{int(reference_mask.sum())} in its neutral item"
                )
            if not torch.equal(targets[mask], targets[reference_mask]):
                raise ValueError(
                    f"unit {unit}: batch row {row} and its neutral item differ in answer"
                )
            item = F.log_softmax(logits[mask], dim=-1)
            total = total + F.kl_div(item, reference, reduction="sum", log_target=True)
            n_tokens += int(mask.sum())
    return total, n_tokens


class AnswerOnlyTrainer(Trainer):
    """`transformers.Trainer` with the answer-only loss described in the module docstring.

    `group_by_unit` draws each micro-batch from `UnitBatchSampler` (seeded with the data seed);
    `consistency_beta` > 0 adds the consistency term and needs `group_by_unit`.
    """

    def __init__(self, *args, group_by_unit=False, consistency_beta=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if consistency_beta < 0:
            raise ValueError(f"consistency_beta must be >= 0, got {consistency_beta}")
        if consistency_beta > 0 and not group_by_unit:
            raise ValueError("the consistency term needs group_by_unit")
        if group_by_unit and self.args.world_size > 1:
            raise ValueError(
                f"group_by_unit supports one process only; the world size is {self.args.world_size}"
            )
        self.group_by_unit = group_by_unit
        self.consistency_beta = consistency_beta
        # compute_loss divides by num_items_in_batch itself; with this flag the Trainer counts the
        # labels of the whole accumulation window and does not divide the loss again.
        self.model_accepts_loss_kwargs = True
        self._condition_loss = None  # summed loss and token count per condition since the last log
        self._consistency_loss = None  # summed KL and token count since the last log

    def get_train_dataloader(self):
        """The Trainer's loader, or under `group_by_unit` one batch per unit (`UnitBatchSampler`)."""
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

    def _add_condition_loss(self, token_losses, rows, condition_ids):
        """Adds the per-token losses to their conditions (no gradient)."""
        with torch.no_grad():
            token_conditions = condition_ids.to(token_losses.device)[rows.to(token_losses.device)]
            sums = torch.bincount(
                token_conditions, weights=token_losses.detach().double(), minlength=len(CONDITIONS)
            )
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

    def log(self, logs, *args, **kwargs):
        """The Trainer's log, plus `loss_<condition>` and `loss_consistency` when computed."""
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
        super().log(logs, *args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Answer-only cross-entropy, plus the consistency term when `consistency_beta` > 0;
        with `return_outputs`, the logits are [n_labels, vocab]."""
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        condition_ids = inputs.pop("condition_ids", None)
        unit_indices = inputs.pop("unit_indices", None)
        degraded = inputs.pop("degraded", None)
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
        token_rows = positions.nonzero(as_tuple=True)[0]
        if condition_ids is not None:
            self._add_condition_loss(token_losses, token_rows, condition_ids)
        loss = token_losses.sum()
        if self.consistency_beta > 0:
            if condition_ids is None or unit_indices is None or degraded is None:
                raise ValueError(
                    "the consistency term needs condition_ids, unit_indices and degraded"
                )
            kl_sum, n_kl_tokens = consistency_kl(
                logits, token_rows, targets, condition_ids, unit_indices, degraded
            )
            self._add_consistency_loss(kl_sum, n_kl_tokens)
            loss = loss + self.consistency_beta * kl_sum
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
