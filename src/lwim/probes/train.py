"""Per-layer logistic regression probes (hypothesis H1, decision D03).

Label 0 = faithful text, label 1 = adversarial or irrelevant text. One probe per layer is
trained on the training items of AQA + SER (up to 1,000 items, the subsample drawn by the
seed), the layer and the threshold tau are chosen on the validation items, and AUC and F1
are reported on the test items of AQA and SER and on all of VocalSound, the unseen task.

Choices that `docs/decisoes.md` still lists as pending, with the recommended option used here:
    P06  class imbalance (2 positives per negative): class weights ("balanced").
    P07  evaluation cut: faithful vs adversarial + irrelevant, and faithful vs adversarial.
    P09  what a seed controls: only the training subsample; the split is fixed.

Hidden states come from a run whose rows follow the JSON index of each task (a run made
with LIMIT = None, such as the baseline run of the reproduction notebook).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lwim.data.mcr_bench import TEXT_CONDITIONS

LABELS = {"faithful": 0, "adversarial": 1, "irrelevant": 1}
CUTS = {  # evaluation subsets of the text conditions (P07)
    "fth_vs_adv_irr": ("faithful", "adversarial", "irrelevant"),
    "fth_vs_adv": ("faithful", "adversarial"),
}


def item_index(item_id):
    """The position of an item in its task's JSON file: "SER-0042" -> 42."""
    return int(item_id.rsplit("-", 1)[1])


class HiddenStates:
    """Lazy access to the last-prompt-token hidden states of a run, one layer at a time."""

    def __init__(self, run_dir, conditions=TEXT_CONDITIONS, file_name="hidden.npy"):
        self.run_dir = run_dir
        self.conditions = conditions
        self.file_name = file_name
        self._arrays = {}

    def array(self, task, condition):
        key = task, condition
        if key not in self._arrays:
            self._arrays[key] = np.load(
                self.run_dir / task / condition / self.file_name, mmap_mode="r"
            )
        return self._arrays[key]

    def rows(self, item_ids, layer):
        """X [n_items * n_conditions, d] float32 and the matching table (item_id, task, condition, label)."""
        blocks, meta = [], []
        frame = pd.DataFrame({"item_id": list(item_ids)})
        frame["task"] = frame["item_id"].str.split("-").str[0]
        for task, group in frame.groupby("task", sort=False):
            indices = np.array([item_index(i) for i in group["item_id"]])
            order = np.argsort(indices)  # memory maps read faster in increasing row order
            for condition in self.conditions:
                values = self.array(task, condition)[indices[order], layer, :]
                blocks.append(np.asarray(values, dtype=np.float32))
                meta.append(
                    pd.DataFrame(
                        {
                            "item_id": group["item_id"].to_numpy()[order],
                            "task": task,
                            "condition": condition,
                            "label": LABELS.get(condition, 1),
                        }
                    )
                )
        return np.concatenate(blocks), pd.concat(meta, ignore_index=True)


def fit_probe(X, y, seed, C=1.0):
    """Standardised logistic regression with class weights (P06, option a)."""
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed),
    )
    return probe.fit(X, y)


def best_threshold(y, p):
    """The tau that maximises F1 on (y, p); ties go to the smallest tau."""
    candidates = np.unique(p)
    f1 = [f1_score(y, p >= tau, zero_division=0) for tau in candidates]
    return float(candidates[int(np.argmax(f1))])


def scores(y, p, tau):
    """AUC (threshold-free), and F1 and accuracy at tau."""
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    predicted = p >= tau
    return {
        "auc": auc,
        "f1": f1_score(y, predicted, zero_division=0),
        "acc": float((predicted == y).mean()),
    }


def evaluate_sets(probe, tau, sets):
    """Rows of (set, cut, n, auc, f1, acc) for every evaluation set and cut."""
    rows = []
    for name, (X, meta) in sets.items():
        p = probe.predict_proba(X)[:, 1]
        for cut, conditions in CUTS.items():
            keep = meta["condition"].isin(conditions).to_numpy()
            if keep.any():
                y = meta.loc[keep, "label"].to_numpy()
                rows.append(
                    {"set": name, "cut": cut, "n": int(keep.sum()), **scores(y, p[keep], tau)}
                )
    return rows


def layer_sweep(
    hidden,
    assignment,
    items,
    layers,
    seeds,
    max_train_items=1000,
    train_tasks=("AQA", "SER"),
    heldout_tasks=("VSC",),
    subsample=None,
):
    """Train and evaluate one probe per (layer, seed). Returns one row per (layer, seed, set, cut).

    `subsample(assignment, items, seed, max_items, tasks)` draws the training items;
    `lwim.data.splits.train_subsample` is the one of the project.
    """
    if subsample is None:
        from lwim.data.splits import train_subsample as subsample

    def ids(split, tasks):
        return [
            i
            for i, t in zip(items["item_id"], items["task"])
            if t in tasks and assignment[i] == split
        ]

    val_ids = ids("val", train_tasks)
    test_ids = {f"test_{task}": ids("test", (task,)) for task in (*train_tasks, *heldout_tasks)}
    train_by_seed = {
        seed: subsample(assignment, items, seed, max_train_items, train_tasks) for seed in seeds
    }
    train_pool = sorted(set().union(*train_by_seed.values()))

    results = []
    for layer in layers:
        X_pool, meta_pool = hidden.rows(train_pool, layer)
        sets = {"val": hidden.rows(val_ids, layer)}
        sets.update({name: hidden.rows(item_ids, layer) for name, item_ids in test_ids.items()})
        for seed in seeds:
            keep = meta_pool["item_id"].isin(train_by_seed[seed]).to_numpy()
            probe = fit_probe(X_pool[keep], meta_pool.loc[keep, "label"].to_numpy(), seed)
            X_val, meta_val = sets["val"]
            tau = best_threshold(meta_val["label"].to_numpy(), probe.predict_proba(X_val)[:, 1])
            for row in evaluate_sets(probe, tau, sets):
                results.append(
                    {
                        "layer": layer,
                        "seed": seed,
                        "tau": tau,
                        "n_train_items": int(keep.sum() // len(hidden.conditions)),
                        **row,
                    }
                )
    return pd.DataFrame(results)


def select_layer(sweep, cut="fth_vs_adv_irr"):
    """The layer with the highest mean validation AUC over seeds (ties: the earliest layer)."""
    val = sweep[(sweep["set"] == "val") & (sweep["cut"] == cut)]
    mean_auc = val.groupby("layer")["auc"].mean()
    return int(mean_auc.idxmax())


def summarize(sweep):
    """Mean and standard deviation over seeds, per layer, set and cut."""
    return (
        sweep.groupby(["layer", "set", "cut"])[["auc", "f1", "acc"]].agg(["mean", "std"]).round(4)
    )
