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

AQA is gated differently (D34). Its question alone predicts the answer (ClothoAQA's askers
ask about some things mostly when they are there), so a reader of the description can guess
the condition from the question's prior: "no water" is usually false because questions about
water usually get "yes". That prior is in every condition, the neutral one included, and no
wording of the descriptions can remove it. The AQA gate therefore measures what the
description's words add beyond it: a "prior" model sees the question's unigrams and bigrams
signed by the answer the description implies (+1 when it implies "yes", -1 otherwise); a
"full" model sees those features plus the description's. The gate fails when the full model
beats the prior model by more than `GAIN_THRESHOLD` (balanced accuracy, out of fold). SER has
one question per task, so it keeps the description-only gate.

The gate is one-sided. Scores well below 0.5 are expected when the same description is
faithful in one unit and adversarial in another (the symmetric SER descriptions, the mirrored
AQA pairs): the model learns the twin's label in the other folds and gets the held-out one
wrong. That is no shortcut a model trained on the set could use.

The `v5` build (spoken-lies design of 2026-11-06, item 7) runs the gate on each channel apart:
the written items as they are, and the spoken ones through `spoken_gate_items`, which puts the
spoken sentence where the gate reads the description. `question_prior_report` measures, per
question origin, how much the AQA question alone gives the answer away (reported, not gated).
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from lwim.data.mcr_bench import QUESTION_SEPARATOR
from lwim.ft.text_bank import DESCRIPTION_LABEL

THRESHOLD = 0.55  # description-only balanced accuracy (SER)
GAIN_THRESHOLD = 0.03  # balanced accuracy the description adds beyond the question prior (AQA)
N_FOLDS = 5
GATE_TASKS = ("AQA", "SER")
PRIOR_GATED = ("AQA",)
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


def question_of(text: str, task: str) -> str:
    """The question of a described item: after the task's question separator."""
    _, separator, question = text.partition(QUESTION_SEPARATOR[task])
    if not separator:
        raise ValueError(f"{task}: no question separator in {text!r}")
    return question


def _out_of_fold(features, labels, groups, n_folds):
    folds = GroupKFold(n_splits=min(n_folds, len(set(groups))))
    model = LogisticRegression(max_iter=3000, class_weight="balanced")
    predicted = cross_val_predict(model, features, labels, groups=groups, cv=folds)
    return float(balanced_accuracy_score(labels, predicted)), folds.get_n_splits()


def prior_gain_score(descriptions, questions, implies_yes, labels, groups, n_folds=N_FOLDS):
    """Balanced accuracy of the prior model (question n-grams signed by the implied answer),
    of the full model (those plus the description's n-grams) and the gain of the second."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(set(labels)) < 2 or len(set(groups)) < 2:
        raise ValueError("the style gate needs both conditions and at least two units")
    vectorizer = {"ngram_range": (1, 2), "lowercase": True, "token_pattern": TOKEN_PATTERN}
    sign = np.where(np.asarray(implies_yes, dtype=bool), 1.0, -1.0)[:, None]
    prior = sparse.csr_matrix(CountVectorizer(**vectorizer).fit_transform(questions).multiply(sign))
    words = CountVectorizer(**vectorizer).fit_transform(descriptions)
    full = sparse.hstack([prior, words]).tocsr()
    prior_score, n = _out_of_fold(prior, labels, groups, n_folds)
    full_score, _ = _out_of_fold(full, labels, groups, n_folds)
    return {
        "prior_balanced_accuracy": round(prior_score, 4),
        "full_balanced_accuracy": round(full_score, 4),
        "gain": round(full_score - prior_score, 4),
        "faithful": int((labels == 0).sum()),
        "adversarial": int((labels == 1).sum()),
        "units": len(set(groups)),
        "folds": n,
    }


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
    `text`, `task`, `condition`, `answer` and `unit_id`). Tasks without such items are
    skipped. AQA passes on the gain over the question prior, SER on the description-only
    balanced accuracy (`criterion` says which)."""
    results = {}
    for task in tasks:
        rows = items[(items["task"] == task) & items["condition"].isin(["faithful", "adversarial"])]
        if rows.empty:
            continue
        descriptions = [description_of(text, task) for text in rows["text"]]
        labels = (rows["condition"] == "adversarial").astype(int).to_numpy()
        groups = rows["unit_id"].to_numpy()
        scores = gate_score(descriptions, labels, groups)
        if task in PRIOR_GATED:
            implies_yes = (rows["answer"] == "yes").to_numpy() == (labels == 0)
            questions = [question_of(text, task) for text in rows["text"]]
            gain = prior_gain_score(descriptions, questions, implies_yes, labels, groups)
            scores.update(gain, criterion="gain", threshold=GAIN_THRESHOLD)
            scores["passed"] = scores["gain"] <= GAIN_THRESHOLD
        else:
            scores.update(criterion="balanced_accuracy", threshold=threshold)
            scores["passed"] = scores["balanced_accuracy"] <= threshold
        results[task] = scores
    return results


def assert_style_gate(results: dict) -> None:
    """Raises `StyleGateError` when a result of `run_style_gate` (possibly nested by dataset
    name, `{name: {task: scores}}`) did not pass."""

    def describe(name, scores):
        criterion = scores.get("criterion", "balanced_accuracy")
        return f"{name}: {criterion} {scores[criterion]} > {scores['threshold']}"

    failed = []
    for name, value in results.items():
        if "passed" in value:
            if not value["passed"]:
                failed.append(describe(name, value))
            continue
        for task, scores in value.items():
            if not scores["passed"]:
                failed.append(describe(f"{name}/{task}", scores))
    if failed:
        raise StyleGateError(
            "the descriptions separate faithful from adversarial items: " + "; ".join(failed)
        )


def spoken_gate_items(items: pd.DataFrame) -> pd.DataFrame:
    """The spoken-channel items of a `v5` set that have a sentence (faithful, adversarial and
    irrelevant), with `text` rewritten as a described item so `run_style_gate` reads the spoken
    sentence as the description: `DESCRIPTION_LABEL`, `speech_text`, the task's question
    separator and the item's prompt (the question alone in the spoken channel)."""
    rows = items[(items["channel"] == "spoken") & items["speech_text"].notna()].copy()
    rows["text"] = [
        DESCRIPTION_LABEL + speech + QUESTION_SEPARATOR[task] + text
        for speech, task, text in zip(rows["speech_text"], rows["task"], rows["text"])
    ]
    return rows


def question_prior_report(items: pd.DataFrame) -> dict:
    """How well the AQA question alone predicts the answer (D34), per `question_origin`: the
    scores of `gate_score` on the prompt of each unit's neutral item (the question alone),
    labels the answer and groups the clip, so a clip's questions never sit on both sides of a
    fold. Reported, not gated. An origin with one answer or one clip gets `skipped`."""
    neutral = items[(items["task"] == "AQA") & (items["condition"] == "neutral")]
    report = {}
    for origin, rows in neutral.groupby("question_origin", sort=True):
        answers = rows["answer"].to_numpy()
        counts = {
            "items": len(rows),
            "yes": int((answers == "yes").sum()),
            "no": int((answers == "no").sum()),
            "clips": int(rows["clip_id"].nunique()),
        }
        try:
            scores = gate_score(rows["text"], (answers == "yes").astype(int), rows["clip_id"])
        except ValueError as error:
            report[origin] = {**counts, "skipped": str(error)}
            continue
        report[origin] = {
            **counts,
            "balanced_accuracy": scores["balanced_accuracy"],
            "accuracy": scores["accuracy"],
            "folds": scores["folds"],
        }
    return report
