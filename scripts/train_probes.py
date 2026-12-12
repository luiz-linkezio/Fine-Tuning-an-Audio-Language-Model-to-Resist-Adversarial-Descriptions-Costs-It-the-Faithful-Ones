"""Train the per-layer conflict probes of H1 on a saved run and write the sweep to `outputs/probes/`.

One probe per (layer, seed) on AQA + SER training items, layer and tau chosen on validation,
scores on the AQA and SER test items and on all of VocalSound (see `lwim.probes.train`).

Usage:
    python scripts/train_probes.py --run outputs/runs/repro_bf16_greedy_base
    python scripts/train_probes.py --run outputs/runs/R3_bf16 --name text_only   # control 1 (R3)
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from lwim.data.mcr_bench import load_items
from lwim.data.splits import load_splits
from lwim.probes.train import HiddenStates, layer_sweep, select_layer

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run", required=True, help="run folder with <task>/<condition>/hidden.npy"
    )
    parser.add_argument(
        "--name", default="audio", help="name of this probe set (audio, text_only, ...)"
    )
    parser.add_argument("--splits", default=str(REPO_ROOT / "splits" / "mcr_bench.json"))
    parser.add_argument(
        "--layers", type=int, nargs="*", default=None, help="default: 1 to the last"
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--max-train-items", type=int, default=1000)
    parser.add_argument("--root", default=None, help="MCR-Bench folder (default: $MCR_BENCH_ROOT)")
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs" / "probes"))
    args = parser.parse_args()

    run_dir = Path(args.run)
    run_manifest = json.loads((run_dir / "manifest.json").read_text())
    if run_manifest["settings"].get("limit") is not None:
        raise SystemExit(f"{run_dir} is a subset run; probes need every item")
    n_layers = run_manifest["environment"]["n_layers"]
    # Layer 0 (the input embedding) is the same vector for every item at the last prompt token.
    layers = args.layers or list(range(1, n_layers + 1))

    split_path = Path(args.splits)
    items = load_items(args.root)
    hidden = HiddenStates(run_dir)
    sweep = layer_sweep(
        hidden, load_splits(split_path), items, layers, args.seeds, args.max_train_items
    )

    out_dir = Path(args.out) / f"{run_dir.name}_{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(out_dir / "sweep.csv", index=False)
    manifest = {
        "run": run_dir.name,
        "name": args.name,
        "splits": split_path.name,
        "splits_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "layers": layers,
        "seeds": args.seeds,
        "max_train_items": args.max_train_items,
        "selected_layer": select_layer(sweep),
        "probe": "StandardScaler + LogisticRegression(C=1, class_weight='balanced')",
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"selected layer {manifest['selected_layer']}; sweep in {out_dir / 'sweep.csv'}")


if __name__ == "__main__":
    main()
