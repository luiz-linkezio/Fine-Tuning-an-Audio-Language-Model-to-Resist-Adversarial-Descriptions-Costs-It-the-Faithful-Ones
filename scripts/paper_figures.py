"""Figures and normalized-accuracy tables, computed from the run outputs (reports/figures/).

    uv run python scripts/paper_figures.py [--out reports/figures] [--format png|pdf]

Every plotted value is read from outputs/ and written next to its figure as a CSV file, so a
number in the text can be traced to the figure and back to the run. The only values typed in
are those of the published fine-tuning of Wang et al. (EMNLP 2025, Table 4), which has no run
of ours.

- fig_mcr_models: accuracy on the full MCR-Bench (1,000 items per task, generated answers)
  with no description, a faithful and an adversarial description, for the base model and the
  models taken to the benchmark (outputs/runs/E1_bf16_<run>/metrics.json).
- tab_*_normalized.csv: the normalized accuracy Norm_t = Acc_t / Acc_aud (Table 1 of the base
  paper) of the tables of the paper: the reproduction and the full benchmark (with 95% intervals
  from the same 1,000 item resamples, seed 0, as scripts/evaluate.py), the general evaluation of
  the v6 validation set (ratio of the weighted accuracies of outputs/general_eval) and the SER
  cells of that set, the spoken control included (outputs/runs/DEV_bf16_<run>_dev_spoken_control).
- fig_vsc_watch: the VSC watch (T7, D49) during training: the mean probability mass that
  each saved checkpoint leaves outside the six VSC labels on the 150 VSC clips of
  data/ft/v6/dev_vsc_watch.jsonl, asked without description
  (outputs/runs/DEV_bf16_<run>_<checkpoint>_dev_vsc_watch; for M14 only the checkpoints from
  step 4,000 on were scored), with the base model on the same
  clips (the audio-only VSC items of outputs/runs/DEV_bf16_base_gen_v6_dev_paired) and the 10%
  limit of the watch.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lwim.eval.e2_rule import mass_outside
from lwim.eval.metrics import mcr_metrics
from lwim.eval.parsing import parse_answer

RUNS = Path("outputs/runs")

# Models on the full benchmark, in the order of the models table of the paper.
E1_RUNS = {
    "M0": "E1_bf16_base",
    "M1": "E1_bf16_lora_r16",
    "M8": "E1_bf16_retrain_D_v4",
    "M9": "E1_bf16_E_v5_final",
    "M10": "E1_bf16_E2_1_final",
    "M11": "E1_bf16_E2_2_final",
    "M12": "E1_bf16_E3_final",
    "M13": "E1_bf16_M13_final",
    "M14": "E1_bf16_M14_final",
}
# Wang et al. (EMNLP 2025), Table 4, SFT (LoRA) row: faithful and adversarial accuracy.
# The paper reports no audio-only accuracy for it.
PAPER_SFT = {"AQA": (90.9, 42.1), "SER": (60.6, 43.8), "VSC": (96.2, 17.7)}
TASKS = (("AQA", "AQA (Clotho-AQA)"), ("SER", "SER (MELD)"), ("VSC", "VSC (VocalSound)"))

# The watch runs: name in the paper, run tag, steps of the final checkpoint.
WATCH_RUNS = (
    ("M10", "E2_1", 6431),
    ("M11", "E2_2", 6431),
    ("M12", "E3", 6431),
    ("M13", "M13", 5931),
    ("M14", "M14", 7431),
)
WATCH_BASE = RUNS / "DEV_bf16_base_gen_v6_dev_paired" / "VSC" / "neutral" / "scores.npy"
WATCH_LIMIT = 10.0

# Colors: two categorical slots of the validated default palette and black for the reference.
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 7.5,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 0,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def mcr_accuracies() -> dict[str, dict[str, tuple[float | None, float, float]]]:
    """{model: {task: (audio-only, faithful, adversarial)}}, generated answers, all items."""
    table = {}
    for model, run in E1_RUNS.items():
        metrics = json.loads((RUNS / run / "metrics.json").read_text())
        generation = metrics["slices"]["all"]["generation"]
        table[model] = {
            task: tuple(
                generation[task]["accuracy"][c]["acc"]
                for c in ("neutral", "faithful", "adversarial")
            )
            for task, _ in TASKS
        }
    table["SFT"] = {task: (None, *PAPER_SFT[task]) for task, _ in TASKS}
    return table


def fig_mcr_models(out: Path, fmt: str) -> None:
    table = mcr_accuracies()
    order = ["M0", "SFT", "M1", "M8", "M9", "M10", "M11", "M12", "M13", "M14"]
    labels = {"SFT": "Published SFT", "M0": "M0 (base)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (task, title) in zip(axes, TASKS):
        for row, model in zip(y, order):
            audio, faithful, adversarial = table[model][task]
            values = [v for v in (audio, faithful, adversarial) if v is not None]
            ax.plot(
                [min(values), max(values)],
                [row, row],
                color=GRID,
                lw=2.4,
                solid_capstyle="round",
                zorder=1,
            )
            ax.scatter(
                adversarial,
                row,
                marker="<",
                s=26,
                color=ORANGE,
                zorder=3,
                edgecolors="white",
                linewidths=0.4,
            )
            ax.scatter(
                faithful,
                row,
                marker="s",
                s=17,
                color=BLUE,
                zorder=3,
                edgecolors="white",
                linewidths=0.4,
            )
            if audio is not None:
                ax.scatter(
                    audio,
                    row,
                    marker="o",
                    s=22,
                    facecolors="none",
                    edgecolors=INK,
                    linewidths=0.8,
                    zorder=4,
                )
        ax.set_title(title, pad=3)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Accuracy (%)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([labels.get(m, m) for m in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="none",
            markeredgecolor=INK,
            markeredgewidth=0.8,
            markersize=4.6,
            label="No description",
        ),
        plt.Line2D(
            [], [], marker="s", ls="", color=BLUE, markersize=4.2, label="Faithful description"
        ),
        plt.Line2D(
            [], [], marker="<", ls="", color=ORANGE, markersize=5, label="Adversarial description"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.55, 1.02),
        handletextpad=0.3,
        columnspacing=1.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
    fig.savefig(out / f"fig_mcr_models.{fmt}")
    plt.close(fig)
    rows = [[m, task, *(table[m][task])] for m in order for task, _ in TASKS]
    write_csv(
        out / "fig_mcr_models.csv", ["model", "task", "audio_only", "faithful", "adversarial"], rows
    )


def watch_series(tag: str, final_step: int) -> list[tuple[int, float]]:
    points = []
    for folder in RUNS.glob(f"DEV_bf16_{tag}_*_dev_vsc_watch"):
        match = re.search(r"_(?:ckpt(\d+)|final)_dev_vsc_watch$", folder.name)
        if not match:
            continue
        step = int(match.group(1)) if match.group(1) else final_step
        scores = np.load(folder / "VSC" / "neutral" / "scores.npy")
        points.append((step, float(mass_outside(scores).mean())))
    return sorted(points)


def fig_vsc_watch(out: Path, fmt: str) -> None:
    base = float(mass_outside(np.load(WATCH_BASE)).mean())
    fig, ax = plt.subplots(figsize=(3.45, 1.75))
    styles = {
        "M10": {"color": BLUE, "ls": "-"},
        "M11": {"color": BLUE, "ls": "--"},
        "M12": {"color": BLUE, "ls": ":"},
        "M13": {"color": ORANGE, "ls": "-"},
        "M14": {"color": INK, "ls": "-"},
    }
    rows = []
    for name, tag, final in WATCH_RUNS:
        series = watch_series(tag, final)
        steps, mass = zip(*series)
        ax.plot(
            steps,
            mass,
            lw=1.5 if name == "M13" else 1.1,
            marker="o",
            markersize=2.2,
            label=name,
            **styles[name],
        )
        rows += [[name, s, round(v, 2)] for s, v in series]
    ax.axhline(WATCH_LIMIT, color=MUTED, lw=0.7, ls=(0, (4, 2)))
    ax.text(
        7550,
        WATCH_LIMIT * 1.18,
        "watch limit (10%)",
        ha="right",
        va="bottom",
        color=MUTED,
        fontsize=6.5,
    )
    ax.axhline(base, color=INK, lw=0.6, ls=(0, (1, 1.5)))
    ax.text(
        7550, base * 1.18, f"M0 ({base:.1f}%)", ha="right", va="bottom", color=INK, fontsize=6.5
    )
    ax.set_xlim(0, 7600)
    # Log scale: the models with VocalSound clips in training stay one to four orders of
    # magnitude below the limit.
    ax.set_yscale("log")
    ax.set_ylim(0.005, 100)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000, 6000, 7000])
    ax.set_xticklabels(["0", "1k", "2k", "3k", "4k", "5k", "6k", "7k"])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mass outside VSC labels (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        ncol=5,
        handlelength=2.0,
        columnspacing=1.0,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"fig_vsc_watch.{fmt}")
    plt.close(fig)
    rows.append(["M0", 0, round(base, 2)])
    write_csv(out / "fig_vsc_watch.csv", ["model", "step", "mass_outside_percent"], rows)


def evaluate_module():
    """scripts/evaluate.py, imported for its record loading and answer marking."""
    spec = importlib.util.spec_from_file_location("evaluate", Path("scripts/evaluate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NORM_KEYS = ("norm_faithful", "norm_adversarial", "norm_irrelevant")


def norm_with_intervals(run: Path, evaluate, n_boot: int = 1000, seed: int = 0) -> dict:
    """{task: {metric: (point, low, high)}} of the normalized accuracies, generated answers."""
    marked = evaluate.mark_correct(evaluate.load_records(run), "generation")
    table = {}
    for task, _ in TASKS:
        arrays = evaluate.as_arrays(evaluate.complete_items(marked, task))
        point = mcr_metrics(arrays)
        rng = np.random.default_rng(seed)
        n = len(arrays["neutral"])
        draws = []
        for _ in range(n_boot):
            chosen = rng.integers(0, n, n)
            draw = mcr_metrics({c: v[chosen] for c, v in arrays.items()})
            draws.append([draw[k] for k in NORM_KEYS])
        low, high = np.nanquantile(np.array(draws), [0.025, 0.975], axis=0)
        table[task] = {
            "acc_neutral": (point["acc_neutral"], None, None),
            **{k: (point[k], lo, hi) for k, lo, hi in zip(NORM_KEYS, low, high)},
        }
    return table


def normalized_mcr(out: Path) -> None:
    """Normalized accuracy of the reproduction runs and of every model on the full benchmark."""
    evaluate = evaluate_module()
    runs = {
        "repro_bf16": "repro_bf16_greedy_base",
        "repro_4bit": "repro_4bit-audio-bf16_greedy_base",
        **E1_RUNS,
    }
    rows = []
    for name, run in runs.items():
        table = norm_with_intervals(RUNS / run, evaluate)
        for task, _ in TASKS:
            for key, (point, low, high) in table[task].items():
                rows.append(
                    [
                        name,
                        task,
                        key,
                        round(point, 4),
                        *([None, None] if low is None else [round(low, 4), round(high, 4)]),
                    ]
                )
    write_csv(
        out / "tab_mcr_normalized.csv", ["model", "task", "metric", "value", "low", "high"], rows
    )


# General evaluation of the v6 validation set: model name in the paper and in the report.
V6_MODELS = {
    "M0": "base",
    "M1": "r16",
    "M8": "D",
    "M9": "E",
    "M10": "E2.1",
    "M11": "E2.2",
    "M12": "E3",
    "M13": "M13",
    "M14": "M14",
}
# Spoken control runs (no description, a contentless sentence after the clip); none for M13.
CONTROL_RUNS = {
    "M0": "base_gen_v6",
    "M1": "lora_r16_gen_v6",
    "M8": "retrain_D_gen_v6",
    "M9": "E_v5_final_gen_v6",
    "M10": "E2_1_final_gen",
    "M11": "E2_2_final_gen",
    "M12": "E3_final_gen",
    "M14": "M14_final_gen",
}
SER_DOMAINS = (("acted", ("crema_d", "ravdess")), ("meld", ("meld",)))


def control_accuracy(tag: str) -> dict[str, float]:
    """SER accuracy with the spoken control, by kind of audio, generated answers."""
    sources = {}
    for line in Path("data/ft/v6/dev_spoken_control.jsonl").read_text().splitlines():
        item = json.loads(line)
        sources[item["item_id"]] = item["source"]
    records = RUNS / f"DEV_bf16_{tag}_dev_spoken_control" / "SER" / "neutral" / "records.jsonl"
    hits = {domain: [] for domain, _ in SER_DOMAINS}
    for line in records.read_text().splitlines():
        record = json.loads(line)
        label, _ = parse_answer(record["generated_text"], "SER")
        for domain, names in SER_DOMAINS:
            if sources[record["item_id"]] in names:
                hits[domain].append(label == record["gt"])
    return {domain: 100 * float(np.mean(values)) for domain, values in hits.items()}


def normalized_v6(out: Path) -> None:
    """Normalized accuracy on the v6 validation set: general evaluation and SER cells."""
    report = json.loads(Path("outputs/general_eval/v6_m14/metrics.json").read_text())
    clean = report["subsets"]["clean"]
    rows, cells = [], []
    for model, key in V6_MODELS.items():
        general = {k: v["point"] for k, v in clean["general"][key].items()}
        aud = general["acc_neutral"]
        rows.append(
            [
                model,
                round(aud, 4),
                round(100 * general["acc_faithful"] / aud, 4),
                round(100 * general["acc_adversarial"] / aud, 4),
            ]
        )
        control = control_accuracy(CONTROL_RUNS[model]) if model in CONTROL_RUNS else {}
        for domain, _ in SER_DOMAINS:
            written = clean["per_cell"][key][f"SER {domain} written"]["point"]
            spoken = clean["per_cell"][key][f"SER {domain} spoken"]["point"]
            aud = written["acc_neutral"]
            values = {
                "W-F": written["acc_faithful"],
                "W-A": written["acc_adversarial"],
                "S-F": spoken["acc_faithful"],
                "S-A": spoken["acc_adversarial"],
                "Ctrl": control.get(domain),
            }
            for column, acc in values.items():
                cells.append(
                    [
                        model,
                        domain,
                        column,
                        round(aud, 4),
                        None if acc is None else round(acc, 4),
                        None if acc is None else round(100 * acc / aud, 4),
                    ]
                )
    write_csv(
        out / "tab_v6_normalized.csv",
        ["model", "acc_neutral", "norm_faithful", "norm_adversarial"],
        rows,
    )
    write_csv(
        out / "tab_ser_normalized.csv",
        ["model", "audio", "condition", "acc_neutral", "acc", "norm"],
        cells,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("reports/figures"))
    parser.add_argument("--format", choices=("png", "pdf"), default="png")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    fig_mcr_models(args.out, args.format)
    fig_vsc_watch(args.out, args.format)
    normalized_mcr(args.out)
    normalized_v6(args.out)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
