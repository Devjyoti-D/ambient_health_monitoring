"""Run the whole analysis end to end.

    python run_all.py                 # assumes data already downloaded
    python run_all.py --download      # fetch the dataset first (~6 GB)
    python run_all.py --no-deep       # skip all neural networks (CPU-only machines, ~15 min)
    python run_all.py --tune          # also run nested tuning of the ResNet HR model (~3 h extra on GPU)

Set AHM_DATA_DIR to point at the dataset folder if it is not ./data.
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42


def step(title: str, args: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    t = time.time()
    env = dict(os.environ, PYTHONHASHSEED=str(SEED))
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)
    print(f"--- {title}: {time.time() - t:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-deep", action="store_true", help="skip the neural networks")
    ap.add_argument("--tune", action="store_true", help="also run nested tuning of the ResNet HR model")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args()
    random.seed(SEED)

    if args.download:
        step("Download dataset", ["download_data.py"])
    step("Demodulate radar and detect ECG R-peaks", ["scripts/preprocess_all.py", "--workers", str(args.workers)])
    step("Window table, tracking and quality scoring (LOSO)",
         ["scripts/score_quality.py", "--rebuild"] + (["--no-cnn"] if args.no_deep else []))
    if not args.no_deep:
        step("Deep HR estimators and ResNet quality model (LOSO, GPU)",
             ["scripts/deep_models.py", "--runs", "resnet:hr", "simple:hr", "transformer:hr", "inception:hr",
              "resnet:quality"])
        if args.tune:
            step("Nested hyper-parameter tuning of the ResNet HR model (LOSO, GPU)", ["scripts/tune_deep_hr.py"])
    step("Tables and figures", ["scripts/make_report.py"])
    step("Blood-pressure exploration", ["scripts/bp_exploration.py"])
    print("\nDone. See results/figures and results/tables.")


if __name__ == "__main__":
    main()
