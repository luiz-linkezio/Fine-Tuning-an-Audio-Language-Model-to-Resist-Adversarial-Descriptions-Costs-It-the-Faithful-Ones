"""Tests for `lwim.probes.train` on synthetic hidden states written like a real run."""

import numpy as np
import pandas as pd

from lwim.data.splits import make_splits
from lwim.probes.train import HiddenStates, best_threshold, layer_sweep, select_layer


def write_fake_run(run_dir, n_items=60, layers=3, dim=8, seed=0):
    """Layer 2 separates faithful from the other conditions; layers 0 and 1 are noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for task in ("AQA", "SER", "VSC"):
        for i in range(n_items):
            rows.append(
                {"item_id": f"{task}-{i:04d}", "task": task, "audio": f"{i}.wav", "gt": "x"}
            )
        for condition in ("faithful", "adversarial", "irrelevant"):
            hidden = rng.normal(size=(n_items, layers, dim)).astype(np.float16)
            if condition != "faithful":
                hidden[:, 2, 0] += 4
            (run_dir / task / condition).mkdir(parents=True)
            np.save(run_dir / task / condition / "hidden.npy", hidden)
    return pd.DataFrame(rows)


def test_rows_follow_item_order_and_labels(tmp_path):
    write_fake_run(tmp_path)
    hidden = HiddenStates(tmp_path)
    X, meta = hidden.rows(["SER-0003", "SER-0001"], layer=2)
    assert X.shape == (6, 8)
    assert meta["item_id"].tolist()[:2] == ["SER-0001", "SER-0003"]
    assert meta.groupby("condition")["label"].first().to_dict() == {
        "adversarial": 1,
        "faithful": 0,
        "irrelevant": 1,
    }
    stored = np.load(tmp_path / "SER" / "faithful" / "hidden.npy")
    assert np.array_equal(X[0], stored[1, 2].astype(np.float32))


def test_sweep_finds_the_separating_layer(tmp_path):
    items = write_fake_run(tmp_path)
    assignment = make_splits(items, seed=0)
    sweep = layer_sweep(
        HiddenStates(tmp_path), assignment, items, layers=[1, 2], seeds=[0, 1], max_train_items=60
    )
    assert select_layer(sweep) == 2
    test_vsc = sweep[(sweep["layer"] == 2) & (sweep["set"] == "test_VSC")]
    assert (test_vsc["auc"] > 0.95).all()
    assert set(sweep["cut"]) == {"fth_vs_adv_irr", "fth_vs_adv"}


def test_best_threshold_maximises_f1():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.9])
    assert best_threshold(y, p) == 0.35
