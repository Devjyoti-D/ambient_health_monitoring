"""Comparison of heart-rate estimators and the primary (deep) system.

Estimators
----------
* ``spectral``  strongest 0.8-3 Hz peak per window (classic baseline)
* ``viterbi``   HMM tracking across the whole recording (offline)
* ``forward``   HMM forward filtering (causal, real-time capable)
* ``deep_*``    1-D networks that output an HR distribution, trained LOSO
* ``deep_ens``  mean of the HR distributions of all trained deep architectures
                (pre-registered as the primary system before its parts were compared)

Each estimator is reported with no rejection and, where it has one, with its
confidence score at matched coverage. The deep system's operating threshold
is label-free: per held-out subject, the 20th percentile of the confidence of
the *other* subjects' windows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotstyle
from .deep import decode_hr
from .pipeline import cache_dir
from .sqi import GOOD_BPM, rejection_curve, summary_at

C = plotstyle.COLORS
DEEP_ARCHS = ["simple", "resnet", "transformer", "inception"]
DEEP_LABELS = {"simple": "Simple CNN", "resnet": "ResNet-1D", "transformer": "CNN-Transformer",
               "inception": "InceptionTime"}
REJECT_FRACTION = 0.2


def add_deep_estimates(v: pd.DataFrame) -> list[str]:
    """Adds hr_deep_<arch>/conf_deep_<arch> columns for every trained architecture and the ensemble."""
    probs = {}
    for a in DEEP_ARCHS:
        f = cache_dir() / f"deep_{a}_hr.npy"
        if f.exists():
            probs[a] = np.load(f).astype(np.float64)
            v[f"hr_deep_{a}"], v[f"conf_deep_{a}"] = decode_hr(probs[a])
    if len(probs) > 1:
        v["hr_deep_ens"], v["conf_deep_ens"] = decode_hr(np.mean(list(probs.values()), axis=0))
    # nested-tuned ResNet (scripts/tune_deep_hr.py): reported alongside, not part of the ensemble
    f = cache_dir() / "deep_resnet_hr_nested.npy"
    if f.exists():
        v["hr_deep_resnet_nested"], v["conf_deep_resnet_nested"] = decode_hr(np.load(f).astype(np.float64))
    return list(probs)


def label_free_accept(v: pd.DataFrame, conf_col: str, reject: float = REJECT_FRACTION) -> pd.Series:
    acc = pd.Series(False, index=v.index)
    for s in v["subject"].unique():
        te = v["subject"] == s
        thr = v.loc[~te, conf_col].quantile(reject)
        acc[te] = v.loc[te, conf_col] >= thr
    return acc


def estimator_table(v: pd.DataFrame, estimators: dict[str, tuple[str, str | None]],
                    coverages=(0.8, 0.6, 0.4)) -> pd.DataFrame:
    """estimators: label -> (hr column, confidence column or None)."""
    rows = []
    for lab, (hr, conf) in estimators.items():
        e = (v[hr] - v["hr_ecg"]).abs().to_numpy()
        row = {"estimator": lab, "mae_100": e.mean(), "median_100": np.median(e), "within5_100": np.mean(e < GOOD_BPM),
               "harmonic_errors": int((v[hr] / v["hr_ecg"]).between(1.8, 2.2).sum())}
        if conf is not None:
            curve = rejection_curve(v[conf].to_numpy(), e)
            for c in coverages:
                pt = summary_at(curve, c)
                row[f"mae_{int(c * 100)}"] = pt["mae"]
                row[f"within5_{int(c * 100)}"] = pt["within5"]
        rows.append(row)
    return pd.DataFrame(rows)


def fig_estimators(v: pd.DataFrame, estimators: dict[str, tuple[str, str | None]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    palette = [C["muted"], C["resp"], C["bp"], C["radar"], C["ecg"], C["heart"], C["accent"], "#f2a600"]
    for (lab, (hr, conf)), col in zip(estimators.items(), palette):
        e = (v[hr] - v["hr_ecg"]).abs().to_numpy()
        if conf is None:
            ax.plot([100], [e.mean()], "o", ms=8, color=col, label=f"{lab} (no confidence)")
        else:
            c = rejection_curve(v[conf].to_numpy(), e)
            ax.plot(c["kept"] * 100, c["mae"], lw=2, color=col, label=lab)
    ax.invert_xaxis()
    ax.set(xlabel="Windows kept (%)", ylabel="Mean absolute error vs ECG (bpm)", ylim=(0, None),
           title="Heart-rate estimators on unseen subjects, with confidence-based rejection")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def as_primary(v: pd.DataFrame, hr_col: str) -> pd.DataFrame:
    """Copy of the table where the generic report columns refer to the chosen estimator."""
    w = v.copy()
    w["hr_spectral"] = w[hr_col]
    w["err"] = w[hr_col] - w["hr_ecg"]
    w["abs_err"] = w["err"].abs()
    return w
