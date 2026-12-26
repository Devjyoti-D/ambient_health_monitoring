"""Learned window-quality classifiers, validated leave-one-subject-out (LOSO).

The target is whether the radar HR of a window is within 5 bpm of the ECG.
The ECG is used **only as a training label**; at test time the classifier
sees radar-derived features alone. For each of the N subjects, a model is
trained on the other N-1 subjects and scores the held-out subject's windows,
so every reported number comes from people the model has not seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .quality import FEATURES
from .sqi import GOOD_BPM

SEED = 42

MODEL_FEATURES = FEATURES + ["resp_rate", "hr_spectral"]


def make_model(name: str):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=50, l2_regularization=1.0,
                                              random_state=SEED)
    raise ValueError(name)


def labels(df: pd.DataFrame) -> np.ndarray:
    return (df["abs_err"].to_numpy() < GOOD_BPM).astype(int)


def loso_predict(df: pd.DataFrame, name: str, features: list[str] = MODEL_FEATURES) -> np.ndarray:
    """Out-of-subject probability that each window is good."""
    X = df[features].to_numpy(float)
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nanmedian(X, axis=0)
    y = labels(df)
    groups = df["subject"].to_numpy()
    out = np.full(len(df), np.nan)
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        Xtr = np.where(np.isnan(X[tr]), med, X[tr])  # imputation constant is label-free
        Xte = np.where(np.isnan(X[te]), med, X[te])
        m = make_model(name).fit(Xtr, y[tr])
        out[te] = m.predict_proba(Xte)[:, 1]
    return out
