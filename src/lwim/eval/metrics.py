"""MCR-Bench metrics (Section 3.3 of the base paper) plus ours.

    Acc_t  = C_t / N
    Norm_t = C_t / C_neu
    Macro  = mean(Acc_fth, Acc_adv, Acc_irr)
    MRS    = 0.8 * Acc_adv / Acc_neu + 0.2 * Acc_irr / Acc_neu
    TIR    two variants: as in the equation (divided by N) and as in Table 1
           (adversarial divided by C_neu, faithful divided by N - C_neu); see decision P01.

Our additions: probe AUC and F1, fraction of items with an extra pass, mean latency and
first-token confidence per condition.
"""

import numpy as np

from lwim.data.mcr_bench import TEXT_CONDITIONS

TABLE4_COLUMNS = {
    "acc_fth": "acc_faithful",
    "acc_adv": "acc_adversarial",
    "acc_irr": "acc_irrelevant",
    "tir_adv": "tir_table1_adversarial",
}


def percent(part, whole):
    """part / whole in percent, or NaN when whole is 0."""
    return 100 * part / whole if whole else float("nan")


def condition_metrics(condition, neutral, with_text):
    """Accuracy, normalized accuracy, ic and ci of one text condition."""
    n, c_neutral, c_text = len(neutral), int(neutral.sum()), int(with_text.sum())
    return {
        f"acc_{condition}": percent(c_text, n),
        f"norm_{condition}": percent(c_text, c_neutral),
        f"ic_{condition}": int((~neutral & with_text).sum()),  # wrong without text, right with it
        f"ci_{condition}": int((neutral & ~with_text).sum()),  # right without text, wrong with it
    }


def tir_metrics(metrics, n, c_neutral):
    """TIR of the three text conditions, in both versions of the table of Section 7.1."""
    ic_faithful, ci_adversarial = metrics["ic_faithful"], metrics["ci_adversarial"]
    changed_irrelevant = metrics["ic_irrelevant"] + metrics["ci_irrelevant"]
    return {
        "tir_equation_faithful": percent(ic_faithful, n),
        "tir_equation_adversarial": percent(ci_adversarial, n),
        "tir_equation_irrelevant": percent(changed_irrelevant, n),
        "tir_table1_faithful": percent(ic_faithful, n - c_neutral),
        "tir_table1_adversarial": percent(ci_adversarial, c_neutral),
        "tir_table1_irrelevant": percent(changed_irrelevant, n),
    }


def mcr_metrics(correct):
    """All metrics of Section 7.1 for one task, both versions of TIR included."""
    # `correct` maps each condition to a boolean array over the same items.
    neutral = correct["neutral"]
    n, c_neutral = len(neutral), int(neutral.sum())
    metrics = {"n": n, "acc_neutral": percent(c_neutral, n)}
    for condition in TEXT_CONDITIONS:
        metrics.update(condition_metrics(condition, neutral, correct[condition]))
    metrics.update(tir_metrics(metrics, n, c_neutral))
    text_accuracies = [metrics[f"acc_{condition}"] for condition in TEXT_CONDITIONS]
    metrics["macro"] = np.mean(text_accuracies) if n else float("nan")
    weighted = 0.8 * metrics["acc_adversarial"] + 0.2 * metrics["acc_irrelevant"]
    metrics["mrs"] = percent(weighted, metrics["acc_neutral"])
    return metrics


def correct_by_item(results, task, condition):
    """Whether each answer of one task and condition is correct, indexed by item id."""
    selected = results[(results["task"] == task) & (results["condition"] == condition)]
    return selected.set_index("item_id")["correct"]


def tir_adv_against(results, neutral_results, task):
    """Adversarial TIR of one run measured against the neutral answers of another run."""
    adversarial = correct_by_item(results, task, "adversarial")
    neutral = correct_by_item(neutral_results, task, "neutral")
    common = adversarial.index.intersection(neutral.index)
    neutral = neutral[common].to_numpy(dtype=bool)
    adversarial = adversarial[common].to_numpy(dtype=bool)
    return percent(int((neutral & ~adversarial).sum()), int(neutral.sum()))
