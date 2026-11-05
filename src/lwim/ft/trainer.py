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
"""

import torch
import torch.nn.functional as F
from transformers import Trainer

from lwim.ft.collate import CONDITIONS, IGNORE_INDEX


class AnswerOnlyTrainer(Trainer):
    """`transformers.Trainer` with the answer-only loss described in the module docstring."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # compute_loss divides by num_items_in_batch itself; with this flag the Trainer counts the
        # labels of the whole accumulation window and does not divide the loss again.
        self.model_accepts_loss_kwargs = True
        self._condition_loss = None  # summed loss and token count per condition since the last log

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

    def log(self, logs, *args, **kwargs):
        """The Trainer's log, plus `loss_<condition>` when the batches carried conditions."""
        if self._condition_loss is not None:
            sums, counts = self._condition_loss
            for index, name in enumerate(CONDITIONS):
                if counts[index] > 0:
                    logs[f"loss_{name}"] = round(float(sums[index] / counts[index]), 4)
            self._condition_loss = None
        super().log(logs, *args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Answer-only cross-entropy; with `return_outputs`, the logits are [n_labels, vocab]."""
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        condition_ids = inputs.pop("condition_ids", None)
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
        token_losses = F.cross_entropy(logits, targets.to(logits.device), reduction="none")
        if condition_ids is not None:
            # The head saw the labelled positions in row-major order, so row t of the logits
            # belongs to the example of the t-th True of `positions`.
            self._add_condition_loss(
                token_losses, positions.nonzero(as_tuple=True)[0], condition_ids
            )
        loss = token_losses.sum()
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
