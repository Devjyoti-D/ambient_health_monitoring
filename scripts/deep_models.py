"""Train the deep models leave-one-subject-out and store their out-of-subject outputs.

    python scripts/deep_models.py --runs resnet:quality inception:quality transformer:quality \
        hybrid:quality resnet:hr

Outputs: results/cache/deep_<arch>_<task>.npy (rows aligned with window_scores.csv)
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

from ahm.deep import loso_train, window_tensor3  # noqa: E402
from ahm.models import MODEL_FEATURES, labels  # noqa: E402
from ahm.pipeline import cache_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="arch:task pairs")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--smoke", action="store_true", help="1 fold, 1 epoch: timing/bug check")
    args = ap.parse_args()

    v = pd.read_csv(cache_dir() / "windows.csv")
    v = v[v["ref_ok"]].reset_index(drop=True)
    xpath = cache_dir() / "X3.npy"
    if xpath.exists():
        X = np.load(xpath)
    else:
        t = time.time()
        X = window_tensor3(v)
        np.save(xpath, X)
        print(f"window tensor {X.shape} in {time.time() - t:.0f} s")
    groups = v["subject"].to_numpy()
    F = v[MODEL_FEATURES].to_numpy(float)
    F = np.where(np.isfinite(F), F, np.nan)
    F = np.where(np.isnan(F), np.nanmedian(F, 0), F)
    F = np.sign(F) * np.log1p(np.abs(F))  # tame heavy-tailed ratios before the MLP

    if args.smoke:  # keep 2 subjects' worth of test data so one fold runs quickly
        keep = np.isin(groups, np.unique(groups)[:1]) | (np.random.default_rng(0).random(len(v)) < 0.5)
        X, F, v, groups = X[keep], F[keep], v[keep].reset_index(drop=True), groups[keep]

    for run in args.runs:
        arch, task = run.split(":")
        y = labels(v) if task == "quality" else v["hr_ecg"].to_numpy()
        t = time.time()
        if args.smoke:
            g = np.where(groups == np.unique(groups)[0], groups, "train")
            out = loso_train(X, g, task, arch, y, F if arch == "hybrid" else None, epochs=1)
            print(f"SMOKE {run}: {time.time() - t:.0f} s for 1 fold x 1 epoch on {len(v)} windows")
            continue
        out = loso_train(X, groups, task, arch, y, F if arch == "hybrid" else None, epochs=args.epochs,
                         ckpt_dir=cache_dir() / "folds" / f"{arch}_{task}_e{args.epochs}")
        np.save(cache_dir() / f"deep_{arch}_{task}.npy", out)
        print(f"DONE {run} in {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
