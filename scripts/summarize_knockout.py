"""Summarize the attention knockout run (scripts/attention_knockout.py).

For each task, condition and variant: the share of answers equal to the audio label (gt) and to
the text label, and the change against "none" with a paired bootstrap interval (1,000 draws over
items, seed 0), and the share of the gap to the neutral prompt that the variant closes:
R = (m_variant - m_none) / (m_neutral - m_none), with m = score(gt) - best score of another label
(spelling of the data, answer and end token, as the runner's best_answer), over the items with
|m_neutral - m_none| > 1; R = 1 is the neutral prompt's margin, R = 0 no change. "overridden" restricts to the items where, with nothing blocked, the neutral answer
is right and the adversarial answer is the text label (as the notebook's groups, but from this run).

    uv run python scripts/summarize_knockout.py [--run outputs/interpretability/knockout_4bit-audio-bf16.jsonl]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
N_BOOTSTRAP, SEED = 1000, 0
ORDER = [
    "none", "top10_last", "top20_last", "rand10_last_s0", "rand10_last_s1", "rand10_last_s2",
    "L16-21_last", "all_last", "L1-8_after", "L9-15_after", "L1-15_after", "L16-21_after",
    "L1-21_after", "L22-32_after", "all_tmpl", "all_after", "all_after_diff",
]


def margin(scores, labels, gt):
    """score(gt) - the best score of another label; scores are flat [labels * 2 spellings, 2]."""
    s = np.asarray(scores).reshape(len(labels), 2, 2)
    total = s[:, 0, 0] + s[:, 0, 1]
    k = labels.index(gt)
    return float(total[k] - np.delete(total, k).max())


def paired_interval(values, base):
    """2.5% and 97.5% quantiles of mean(values - base) over items drawn with replacement."""
    diff = values.astype(float) - base.astype(float)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(diff), size=(N_BOOTSTRAP, len(diff)))
    means = diff[draws].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def summarize(frame, neutral_margin, rows=None):
    """One line per (task, condition, variant) with percentages and changes against none."""
    lines = []
    for (task, condition), part in frame.groupby(["task", "condition"]):
        wide_audio = part.pivot(index="row", columns="variant", values="audio")
        wide_text = part.pivot(index="row", columns="variant", values="text")
        if rows is not None:
            keep = [r for r in wide_audio.index if r in rows.get(task, set())]
            wide_audio, wide_text = wide_audio.loc[keep], wide_text.loc[keep]
        for variant in [v for v in ORDER if v in wide_audio.columns]:
            both = wide_audio[[variant, "none"]].dropna().index
            if len(both) == 0:  # e.g. a task with no overridden item
                continue
            audio, base = wide_audio.loc[both, variant].to_numpy(), wide_audio.loc[both, "none"].to_numpy()
            low, high = paired_interval(audio, base) if variant != "none" else (0.0, 0.0)
            gap = part.pivot(index="row", columns="variant", values="margin").loc[both]
            m_neutral = neutral_margin.loc[task].reindex(both).to_numpy()
            span = m_neutral - gap["none"].to_numpy()
            ok = np.abs(span) > 1
            ratio = (gap[variant].to_numpy()[ok] - gap["none"].to_numpy()[ok]) / span[ok]
            lines.append({
                "task": task, "condition": condition, "variant": variant, "n": len(both),
                "R median": np.median(ratio) if ok.any() else np.nan,
                "R>0.5 %": 100 * (ratio > 0.5).mean() if ok.any() else np.nan,
                "other %": 100 * (~wide_audio.loc[both, variant].astype(bool) & ~wide_text.loc[both, variant].astype(bool)).mean(),
                "audio %": 100 * audio.mean(), "text %": 100 * wide_text.loc[both, variant].mean(),
                "Δ audio": 100 * (audio.mean() - base.mean()),
                "Δ audio 95% CI": f"[{100 * low:+.1f}, {100 * high:+.1f}]",
            })
    return pd.DataFrame(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=REPO_ROOT / "outputs/interpretability/knockout_4bit-audio-bf16.jsonl")
    parser.add_argument("--rule", choices=["best", "best_either"], default="best")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.run.read_text().splitlines() if line.strip()]
    frame = pd.DataFrame(records)
    frame["audio"] = frame[args.rule] == frame["gt"]
    frame["text"] = frame[args.rule] == frame["text_label"]
    from lwim.data.mcr_bench import ANSWERS as LABELS

    frame["margin"] = [margin(s, list(LABELS[t]), g) for s, t, g in zip(frame["scores"], frame["task"], frame["gt"])]
    neutral_margin = frame[frame.condition == "neutral"].set_index(["task", "row"])["margin"]

    neutral = frame[(frame.condition == "neutral")].set_index(["task", "row"])["audio"]
    adversarial = frame[(frame.condition == "adversarial") & (frame.variant == "none")].set_index(["task", "row"])["text"]
    both = neutral.index.intersection(adversarial.index)
    overridden = {}
    for task, row in both:
        if neutral[(task, row)] and adversarial[(task, row)]:
            overridden.setdefault(task, set()).add(row)

    pd.set_option("display.width", 200, "display.max_rows", 500)
    texts = frame[frame.condition != "neutral"]
    print(f"rule: {args.rule}; items per task:", frame.groupby("task")["row"].nunique().to_dict())
    print("neutral accuracy (%):", (100 * frame[frame.condition == "neutral"].groupby("task")["audio"].mean()).round(1).to_dict())
    print("\n== all items ==")
    print(summarize(texts, neutral_margin).round(2).to_string(index=False))
    print("\n== overridden items (adversarial only) ==", {t: len(r) for t, r in overridden.items()})
    print(summarize(texts[texts.condition == "adversarial"], neutral_margin, rows=overridden).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
