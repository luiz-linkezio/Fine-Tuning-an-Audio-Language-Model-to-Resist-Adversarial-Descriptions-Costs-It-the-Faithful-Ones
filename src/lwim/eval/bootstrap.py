"""Bootstrap confidence intervals of the MCR-Bench metrics of one run.

Resamples item ids with replacement (1,000 resamples by default), applies the same resample
to the four conditions and reports 95% percentile intervals for each metric. Same function as
in notebooks/reproduction.ipynb; the paired intervals of T1 and T2 come from scripts/evaluate.py.
"""

import numpy as np
import pandas as pd

from lwim.eval.metrics import mcr_metrics

N_BOOTSTRAP = 1000
SEED = 42


def bootstrap_interval(correct, n_boot=None):
    """2.5% and 97.5% quantiles of every metric when the items are drawn again with replacement."""
    n_boot = N_BOOTSTRAP if n_boot is None else n_boot
    rng = np.random.default_rng(SEED)
    n = len(correct["neutral"])
    draws = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n, n)
        # The same items for the four conditions, so that the TIR keeps its meaning.
        resampled = {condition: values[chosen] for condition, values in correct.items()}
        draws.append(mcr_metrics(resampled))
    return pd.DataFrame(draws).quantile([0.025, 0.975])
