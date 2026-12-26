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
BASE_FEATURES = [f for f in MODEL_FEATURES if f not in ("sub_ratio", "harm2_ratio", "low_heart_ratio")]


def make_model(name: str, **params):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=50, l2_regularization=1.0,
                                              random_state=SEED)
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        p = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                 random_state=SEED, n_jobs=8, verbose=-1)
        p.update(params)
        return LGBMClassifier(**p)
    if name == "xgb":
        from xgboost import XGBClassifier

        p = dict(n_estimators=400, learning_rate=0.03, max_depth=6, min_child_weight=5, subsample=0.8,
                 colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", random_state=SEED, n_jobs=8)
        p.update(params)
        return XGBClassifier(**p)
    if name == "catboost":
        from catboost import CatBoostClassifier

        p = dict(iterations=600, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0, thread_count=8,
                 allow_writing_files=False)
        p.update(params)
        return CatBoostClassifier(**p)
    raise ValueError(name)


def labels(df: pd.DataFrame, err_col: str = "abs_err") -> np.ndarray:
    return (df[err_col].abs().to_numpy() < GOOD_BPM).astype(int)


def loso_predict(df: pd.DataFrame, name: str, features: list[str] = MODEL_FEATURES,
                 err_col: str = "abs_err", **params) -> np.ndarray:
    """Out-of-subject probability that each window is good (|error in ``err_col``| < 5 bpm)."""
    X = df[features].to_numpy(float)
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nanmedian(X, axis=0)
    y = labels(df, err_col)
    groups = df["subject"].to_numpy()
    out = np.full(len(df), np.nan)
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        Xtr = np.where(np.isnan(X[tr]), med, X[tr])  # imputation constant is label-free
        Xte = np.where(np.isnan(X[te]), med, X[te])
        m = make_model(name, **params).fit(Xtr, y[tr])
        out[te] = m.predict_proba(Xte)[:, 1]
    return out


def _lgbm_space(rng: np.random.Generator, n: int) -> list[dict]:
    return [dict(num_leaves=int(rng.choice([15, 31, 63, 127])),
                 learning_rate=float(rng.choice([0.01, 0.02, 0.03, 0.05])),
                 n_estimators=int(rng.choice([300, 600, 1000])),
                 min_child_samples=int(rng.choice([20, 50, 100, 200])),
                 colsample_bytree=float(rng.choice([0.5, 0.7, 0.9])),
                 reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 20.0])))
            for _ in range(n)]


def loso_predict_nested(df: pd.DataFrame, features: list[str] = MODEL_FEATURES, n_configs: int = 12,
                        inner_folds: int = 5, verbose: bool = True) -> tuple[np.ndarray, list[dict]]:
    """LightGBM with hyper-parameters chosen *inside* each outer fold.

    For each held-out subject, a random search over ``n_configs`` settings is scored
    by GroupKFold AUC on the remaining subjects only; the best setting is refit on
    all training subjects and scores the held-out subject.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X = df[features].to_numpy(float)
    X = np.where(np.isfinite(X), X, np.nan)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    y = labels(df)
    groups = df["subject"].to_numpy()
    configs = _lgbm_space(np.random.default_rng(SEED), n_configs)
    out = np.full(len(df), np.nan)
    chosen = []
    for k, s in enumerate(np.unique(groups)):
        tr, te = np.flatnonzero(groups != s), np.flatnonzero(groups == s)
        inner = list(GroupKFold(inner_folds).split(X[tr], y[tr], groups[tr]))
        scores = []
        for cfg in configs:
            aucs = []
            for a, b in inner:
                m = make_model("lgbm", **cfg).fit(X[tr][a], y[tr][a])
                aucs.append(roc_auc_score(y[tr][b], m.predict_proba(X[tr][b])[:, 1]))
            scores.append(np.mean(aucs))
        best = configs[int(np.argmax(scores))]
        chosen.append({"subject": s, "inner_auc": float(np.max(scores)), **best})
        out[te] = make_model("lgbm", **best).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if verbose:
            print(f"  nested fold {k + 1:2d}/{len(np.unique(groups))} {s}: inner AUC {np.max(scores):.4f} {best}", flush=True)
    return out, chosen
