"""Style gate of the `v4` build (retrain design of 2026-11-05, "Conjunto v4", item 4).

A logistic regression on word unigrams and bigrams tries to tell faithful from adversarial
items by reading only their description (the preamble and the question stripped), per task,
with `GroupKFold` by unit so that the two descriptions of a unit never sit on both sides of
a fold. If it does better than chance by more than `THRESHOLD - 0.5`, the descriptions give
the condition away and the build fails.

The score is the balanced accuracy of the out-of-fold predictions (the mean of the recall of
each condition), with class weights balanced in the fit: in `v4` most degraded units have no
adversarial item, so faithful items outnumber adversarial ones and plain accuracy would pass
the threshold just by always answering "faithful". In `v4_clean` the two conditions have the
same count and both scores coincide; plain accuracy is reported too.

The gate is one-sided. Scores well below 0.5 are expected when the same description is
faithful in one unit and adversarial in another (the symmetric SER descriptions, the mirrored
AQA pairs): the model learns the twin's label in the other folds and gets the held-out one
wrong. That is no shortcut a model trained on the set could use.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from lwim.data.mcr_bench import QUESTION_SEPARATOR
from lwim.ft.text_bank import DESCRIPTION_LABEL

THRESHOLD = 0.55
N_FOLDS = 5
GATE_TASKS = ("AQA", "SER")
TOKEN_PATTERN = r"(?u)\b\w+\b"  # keeps one-letter words and the "no" of a negation


class StyleGateError(ValueError):
    """The descriptions of some task separate faithful from adversarial items."""


def description_of(text: str, task: str) -> str:
    """The description of a described item: after the preamble's `Description: ` label and
    before the task's question separator."""
    _, label, rest = text.partition(DESCRIPTION_LABEL)
    if not label:
        raise ValueError(f"{task}: no description label in {text!r}")
    description, separator, _ = rest.partition(QUESTION_SEPARATOR[task])
    if not separator:
        raise ValueError(f"{task}: no question separator in {text!r}")
    return description


def gate_score(descriptions, labels, groups, n_folds: int = N_FOLDS) -> dict:
    """Out-of-fold scores of the unigram and bigram logistic regression: `labels` are 1 for
    adversarial and 0 for faithful, `groups` the unit of each description."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    n_groups = len(set(groups))
    if len(set(labels)) < 2 or n_groups < 2:
        raise ValueError("the style gate needs both conditions and at least two units")
    model = make_pipeline(
        CountVectorizer(ngram_range=(1, 2), lowercase=True, token_pattern=TOKEN_PATTERN),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    folds = GroupKFold(n_splits=min(n_folds, n_groups))
    predicted = cross_val_predict(model, list(descriptions), labels, groups=groups, cv=folds)
    return {
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predicted)), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "faithful": int((labels == 0).sum()),
        "adversarial": int((labels == 1).sum()),
        "units": n_groups,
        "folds": folds.get_n_splits(),
    }


def run_style_gate(items: pd.DataFrame, tasks=GATE_TASKS, threshold: float = THRESHOLD) -> dict:
    """{task: scores and `passed`} on the faithful and adversarial items of `items` (with
    `text`, `task`, `condition` and `unit_id`). Tasks without such items are skipped."""
    results = {}
    for task in tasks:
        rows = items[(items["task"] == task) & items["condition"].isin(["faithful", "adversarial"])]
        if rows.empty:
            continue
        scores = gate_score(
            [description_of(text, task) for text in rows["text"]],
            (rows["condition"] == "adversarial").astype(int).to_numpy(),
            rows["unit_id"].to_numpy(),
        )
        scores["threshold"] = threshold
        scores["passed"] = scores["balanced_accuracy"] <= threshold
        results[task] = scores
    return results


def assert_style_gate(results: dict) -> None:
    """Raises `StyleGateError` when a result of `run_style_gate` (possibly nested by dataset
    name, `{name: {task: scores}}`) did not pass."""
    failed = []
    for name, value in results.items():
        if "passed" in value:
            if not value["passed"]:
                failed.append(f"{name}: {value['balanced_accuracy']} > {value['threshold']}")
            continue
        for task, scores in value.items():
            if not scores["passed"]:
                failed.append(
                    f"{name}/{task}: {scores['balanced_accuracy']} > {scores['threshold']}"
                )
    if failed:
        raise StyleGateError(
            "the descriptions separate faithful from adversarial items (balanced accuracy): "
            + "; ".join(failed)
        )
