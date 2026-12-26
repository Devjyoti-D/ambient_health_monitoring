"""Score every reference-valid window with each quality method (LOSO for trained ones).

    python scripts/score_quality.py [--no-cnn]

Writes results/cache/window_scores.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from ahm.models import labels, loso_predict  # noqa: E402
from ahm.pipeline import cache_dir  # noqa: E402
from ahm.sqi import rule_sqi  # noqa: E402
from ahm.windows import build_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the window table from the cache")
    args = ap.parse_args()

    table = cache_dir() / "windows.csv"
    df = build_table(out=table) if args.rebuild or not table.exists() else pd.read_csv(table)
    v = df[df["ref_ok"]].reset_index(drop=True)
    y = labels(v)
    print(f"{len(v)} reference-valid windows, {v.subject.nunique()} subjects, {y.mean():.1%} good")

    v["score_rule"] = rule_sqi(v)
    for name in ("logreg", "gbm", "lgbm"):
        t = time.time()
        v[f"score_{name}"] = loso_predict(v, name)
        print(f"{name}: LOSO AUC {roc_auc_score(y, v[f'score_{name}']):.3f} ({time.time() - t:.0f} s)")
    if not args.no_cnn:
        from ahm.cnn import loso_cnn, window_tensor

        t = time.time()
        X = window_tensor(v)
        print(f"window tensor {X.shape} ({time.time() - t:.0f} s)")
        v["score_cnn"] = loso_cnn(X, y, v["subject"].to_numpy())
        print(f"cnn: LOSO AUC {roc_auc_score(y, v['score_cnn']):.3f} ({time.time() - t:.0f} s)")
        # Simple unweighted average of two out-of-subject probabilities: still LOSO
        v["score_ens"] = 0.5 * (v["score_gbm"] + v["score_cnn"])
        print(f"ensemble: LOSO AUC {roc_auc_score(y, v['score_ens']):.3f}")
    print(f"rule: AUC {roc_auc_score(y, v['score_rule']):.3f}")
    v.to_csv(cache_dir() / "window_scores.csv", index=False)


if __name__ == "__main__":
    main()
