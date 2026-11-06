"""Where does the audio label get lost: in the audio encoder or in the language model?

The class probes of `notebooks/interpretability.ipynb` (Section 4) read the last prompt token
of the language model and found emotion (SER) barely decodable even with no description. This
script asks the same question one step earlier. It runs the base model on the bare question
(the neutral condition) and saves, per clip:

- the output of each of the 32 audio encoder layers, averaged over the clip's frames;
- the encoder output after its pooling layer and layer norm (what the projector receives);
- language model hidden states, every other layer, averaged over the audio positions and at
  the last prompt token (the position of the notebook's probes).

The projector is one linear layer (1280 -> 4096), so it cannot add linearly decodable
information; its output is not probed separately.

Two probe protocols, both with the notebook's probe (standardize, PCA to 256, logistic
regression with C = 0.01) and balanced accuracy:
- "cv": 5-fold cross-validation on the MCR-Bench items, grouped by audio file (as Section 4.3);
- "meld_train" (SER only): fit on clips of the MELD train split that passed the leakage guard
  (`data/ft/v2/train.jsonl`), score on the MCR-Bench SER items (all from MELD test).

Usage:
    uv run python scripts/encoder_probe.py extract --precision 4bit-audio-bf16
    uv run python scripts/encoder_probe.py analyze
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT_DIR = Path("outputs/interpretability/encoder_probe")
FT_DIR = Path("data/ft/v2")
MELD_PER_CLASS = 400  # clips per emotion for the meld_train protocol (fewer when not available)
LM_LAYERS = list(range(0, 33, 2))  # hidden_states index: 0 is the input embeddings
SEED = 42
N_FOLDS = 5


def meld_train_clips():
    """Guard-clean MELD train clips of the v2 set, up to MELD_PER_CLASS per emotion."""
    by_label = defaultdict(dict)
    with (FT_DIR / "train.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["task"] == "SER" and row["source"] == "meld":
                by_label[row["answer"]][row["audio_path"]] = row["clip_id"]
    rng = random.Random(SEED)
    clips = []
    for label in sorted(by_label):
        paths = sorted(by_label[label])
        rng.shuffle(paths)
        for path in paths[:MELD_PER_CLASS]:
            clips.append({"audio_path": str(FT_DIR / path), "gt": label, "group": by_label[label][path]})
    return clips


RAVDESS_LABELS = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry", "06": "fearful",
                  "07": "disgusted", "08": "surprised"}  # 02 (calm) has no MCR-Bench class: dropped
CREMA_D_LABELS = {"ANG": "angry", "DIS": "disgusted", "FEA": "fearful", "HAP": "happy", "NEU": "neutral",
                  "SAD": "sad"}  # no "surprised" in CREMA-D
CREMA_D_SILENT = {"1076_MTI_SAD_XX.wav"}  # all zeros, per the dataset README
CREMA_D_PER_CLASS = 340


def acted_clips(name):
    """Acted-emotion clips (reference sets where the voice carries the emotion), grouped by actor."""
    from lwim.ft.sources import SOURCES_ROOT

    clips = []
    if name == "RAVDESS":
        # 03-01-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav
        for path in sorted((SOURCES_ROOT / "ravdess").rglob("03-01-*.wav")):
            fields = path.stem.split("-")
            if fields[2] in RAVDESS_LABELS:
                clips.append({"audio_path": str(path), "gt": RAVDESS_LABELS[fields[2]], "group": fields[6]})
        return clips
    # CREMA-D: <actor>_<sentence>_<emotion>_<level>.wav; a class-balanced sample
    by_label = defaultdict(list)
    for path in sorted((SOURCES_ROOT / "crema_d").rglob("*.wav")):
        fields = path.stem.split("_")
        if path.name not in CREMA_D_SILENT and len(fields) == 4 and fields[2] in CREMA_D_LABELS:
            by_label[CREMA_D_LABELS[fields[2]]].append({"audio_path": str(path), "gt": CREMA_D_LABELS[fields[2]],
                                                        "group": fields[0]})
    rng = random.Random(SEED)
    for label in sorted(by_label):
        rng.shuffle(by_label[label])
        clips.extend(by_label[label][:CREMA_D_PER_CLASS])
    return clips


def extract(args):
    global OUT_DIR
    OUT_DIR = args.out
    import torch
    from tqdm.auto import tqdm

    from lwim.data.mcr_bench import load_audio, load_task
    from lwim.model.loader import load_model
    from lwim.model.prompts import build_inputs

    model, processor = load_model(args.precision)
    tower = model.model.audio_tower if hasattr(model.model, "audio_tower") else model.audio_tower
    captured = {}

    def keep(name):
        def hook(_module, _inputs, output):
            captured[name] = output[0] if isinstance(output, tuple) else output
        return hook

    handles = [layer.register_forward_hook(keep(f"enc{i + 1}")) for i, layer in enumerate(tower.layers)]
    handles.append(tower.layer_norm.register_forward_hook(keep("enc_out")))

    sets = {}
    for task in ("SER", "VSC"):
        frame = load_task(task)
        sets[task] = {
            "question": frame["neutral"].iloc[0] if task == "SER" else None,
            "items": [
                {"audio_path": p, "gt": g, "group": a, "question": q}
                for p, g, a, q in zip(frame["audio_path"], frame["gt"], frame["audio"], frame["neutral"])
            ],
        }
    ser_question = sets["SER"]["question"]
    sets["MELD_train"] = {
        "items": [dict(clip, question=ser_question) for clip in meld_train_clips()],
    }
    for name in ("RAVDESS", "CREMA_D"):
        sets[name] = {"items": [dict(clip, question=ser_question) for clip in acted_clips(name)]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, spec in sets.items():
        target = OUT_DIR / f"features_{name}.npz"
        if target.exists() and not args.overwrite:
            print(f"{target} exists, skipping")
            continue
        items = spec["items"][: args.limit] if args.limit else spec["items"]
        enc_layers, enc_out, lm_audio, lm_last, labels, groups = [], [], [], [], [], []
        start = time.time()
        for item in tqdm(items, desc=name):
            audio = load_audio(item["audio_path"])
            _, inputs, n_audio = build_inputs(processor, item["question"], audio)
            inputs = inputs.to(model.device)
            captured.clear()
            with torch.inference_mode():
                output = model.model(**inputs, output_hidden_states=True, use_cache=False)  # no lm_head: saves memory on long clips
            # Valid encoder frames before pooling: one per 20 ms of audio (the rest is padding).
            mel_frames = int(inputs["feature_attention_mask"].sum())
            valid = (mel_frames - 1) // 2 + 1
            enc_layers.append(
                np.stack([captured[f"enc{i}"][0, :valid].float().mean(0).cpu().numpy() for i in range(1, 33)])
            )
            enc_out.append(captured["enc_out"][0, :n_audio].float().mean(0).cpu().numpy())
            audio_mask = (inputs["input_ids"][0] == processor.audio_token_id).nonzero().squeeze(-1)
            states = output.hidden_states
            lm_audio.append(np.stack([states[j][0, audio_mask].float().mean(0).cpu().numpy() for j in LM_LAYERS]))
            lm_last.append(np.stack([states[j][0, -1].float().cpu().numpy() for j in LM_LAYERS]))
            labels.append(item["gt"])
            groups.append(item["group"])
        np.savez_compressed(
            target,
            enc_layers=np.asarray(enc_layers, dtype=np.float16),
            enc_out=np.asarray(enc_out, dtype=np.float16),
            lm_audio=np.asarray(lm_audio, dtype=np.float16),
            lm_last=np.asarray(lm_last, dtype=np.float16),
            labels=np.asarray(labels),
            groups=np.asarray(groups),
            lm_layers=np.asarray(LM_LAYERS),
        )
        print(f"{name}: {len(labels)} items in {time.time() - start:.0f} s -> {target}")
    for handle in handles:
        handle.remove()
    manifest = {
        "precision": args.precision,
        "model": "base",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "meld_per_class": MELD_PER_CLASS,
        "lm_layers": LM_LAYERS,
        "seed": SEED,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def make_probe():
    """The probe of notebooks/interpretability.ipynb, Section 4.3."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(), PCA(n_components=256, random_state=SEED), LogisticRegression(C=0.01, max_iter=2000)
    )


def positions(data):
    """(name, [items, dim]) for every probed position."""
    rows = [(f"encoder layer {i + 1}", data["enc_layers"][:, i]) for i in range(32)]
    rows.append(("encoder output (projector input)", data["enc_out"]))
    for k, layer in enumerate(data["lm_layers"]):
        rows.append((f"LM layer {layer}, audio mean", data["lm_audio"][:, k]))
    for k, layer in enumerate(data["lm_layers"]):
        rows.append((f"LM layer {layer}, last token", data["lm_last"][:, k]))
    return [(name, np.asarray(x, dtype=np.float32)) for name, x in rows]


def cv_scores(data):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold

    labels, groups = data["labels"], data["groups"]
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups=groups))
    scores = {}
    for name, x in positions(data):
        fold = [
            balanced_accuracy_score(labels[test], make_probe().fit(x[train], labels[train]).predict(x[test]))
            for train, test in folds
        ]
        scores[name] = (float(np.mean(fold)), float(np.std(fold)))
    return scores


def transfer_scores(train, test):
    from sklearn.metrics import balanced_accuracy_score

    scores = {}
    for (name, x_train), (_, x_test) in zip(positions(train), positions(test)):
        probe = make_probe().fit(x_train, train["labels"])
        scores[name] = float(balanced_accuracy_score(test["labels"], probe.predict(x_test)))
    return scores


def analyze(_args):
    names_on_disk = ("SER", "VSC", "MELD_train", "RAVDESS", "CREMA_D")
    loaded = {n: dict(np.load(OUT_DIR / f"features_{n}.npz")) for n in names_on_disk
              if (OUT_DIR / f"features_{n}.npz").exists()}
    results = {
        "SER cv": cv_scores(loaded["SER"]),
        "VSC cv": cv_scores(loaded["VSC"]),
        "SER meld_train": transfer_scores(loaded["MELD_train"], loaded["SER"]),
    }
    acted = [n for n in ("RAVDESS", "CREMA_D") if n in loaded]
    for n in acted:
        results[f"{n} cv"] = cv_scores(loaded[n])  # folds grouped by actor
    (OUT_DIR / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    names = [name for name, _ in positions(loaded["SER"])]
    lines = [
        "# Encoder probe: balanced accuracy of the audio label",
        "",
        "Base model, neutral prompt (question only). Chance: SER 1/7 = 0.143, VSC 1/6 = 0.167.",
        f"Items: SER {len(loaded['SER']['labels'])}, VSC {len(loaded['VSC']['labels'])}, "
        f"MELD train {len(loaded['MELD_train']['labels'])}"
        + "".join(f", {n} {len(loaded[n]['labels'])} (chance 1/{len(set(loaded[n]['labels']))}, folds by actor)"
                  for n in acted) + ".",
        "",
        "| Position | SER cv | SER meld_train -> MCR | VSC cv |" + "".join(f" {n} cv |" for n in acted),
        "|---|---|---|---|" + "---|" * len(acted),
    ]
    for name in names:
        ser, vsc = results["SER cv"][name], results["VSC cv"][name]
        lines.append(
            f"| {name} | {ser[0]:.3f} ± {ser[1]:.3f} | {results['SER meld_train'][name]:.3f} | "
            f"{vsc[0]:.3f} ± {vsc[1]:.3f} |"
            + "".join(f" {results[n + ' cv'][name][0]:.3f} ± {results[n + ' cv'][name][1]:.3f} |" for n in acted)
        )
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("extract")
    run.add_argument("--precision", default="4bit-audio-bf16")
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--limit", type=int, default=None, help="items per set, for a smoke test")
    run.add_argument("--out", type=Path, default=OUT_DIR)
    sub.add_parser("analyze")
    args = parser.parse_args()
    {"extract": extract, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
