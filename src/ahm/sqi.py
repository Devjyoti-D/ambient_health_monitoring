"""Signal-quality index (SQI) and the accuracy / coverage trade-off.

Rule-based SQI (no training, no ECG): each window gets the mean percentile
rank of four radar-only indicators, each oriented so that higher = better:

* ``peak_fraction``      how clearly the heart-rate peak stands out
* ``second_peak_ratio``  (inverted) how strong the best competing peak is
* ``jump_score``         (inverted) sudden displacement steps: body movement
* ``temporal_dev``       (inverted) disagreement with neighbouring windows

The score lies in [0, 1]. Windows below a threshold are rejected. Because
only ranks are used, the score needs no labels and no tuning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GOOD_BPM = 5.0  # a window is "good" when |radar HR - ECG HR| < 5 bpm

RULE_COMPONENTS = {
    "peak_fraction": +1,
    "second_peak_ratio": -1,
    "jump_score": -1,
    "temporal_dev": -1,
}


def _rank(x: pd.Series) -> pd.Series:
    return x.rank(pct=True, method="average")


def rule_sqi(df: pd.DataFrame, components: dict[str, int] = RULE_COMPONENTS) -> pd.Series:
    parts = [(_rank(df[c]) if s > 0 else 1.0 - _rank(df[c])) for c, s in components.items()]
    return pd.concat(parts, axis=1).mean(axis=1)


def rejection_curve(score: np.ndarray, abs_err: np.ndarray,
                    keep: np.ndarray | None = None) -> pd.DataFrame:
    """MAE / % within 5 bpm when only the top-`keep` fraction by score is retained."""
    keep = np.linspace(0.05, 1.0, 96) if keep is None else keep
    order = np.argsort(-np.asarray(score), kind="stable")
    e = np.asarray(abs_err)[order]
    n = len(e)
    rows = []
    for k in keep:
        m = max(1, int(round(k * n)))
        sel = e[:m]
        rows.append({"kept": m / n, "n": m, "mae": sel.mean(), "median_ae": np.median(sel),
                     "within5": np.mean(sel < GOOD_BPM),
                     "rmse": np.sqrt(np.mean(sel ** 2))})
    return pd.DataFrame(rows)


def summary_at(curve: pd.DataFrame, kept: float) -> pd.Series:
    return curve.iloc[(curve["kept"] - kept).abs().argmin()]
