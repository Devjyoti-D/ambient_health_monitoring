"""Nested hyper-parameter selection for the ResNet-1D HR estimator.

    python scripts/tune_deep_hr.py

Within every leave-one-subject-out fold, 5 of the 29 training subjects form an
inner validation set; each config is scored there (MAE vs ECG) and the winner
is retrained on all 29 subjects. The held-out subject never influences the choice.

Outputs: results/cache/deep_resnet_hr_nested.npy and results/tables/deep_nested_tuning.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ahm.deep import loso_train_nested  # noqa: E402
from ahm.pipeline import cache_dir  # noqa: E402

CONFIGS = [
    {"epochs": 12, "lr": 2e-3, "weight_decay": 1e-2},  # default used everywhere else
    {"epochs": 24, "lr": 2e-3, "weight_decay": 1e-2},  # longer schedule
]


def main() -> None:
    v = pd.read_csv(cache_dir() / "windows.csv")
    v = v[v["ref_ok"]].reset_index(drop=True)
    X = np.load(cache_dir() / "X3.npy")
    out, log = loso_train_nested(X, v["subject"].to_numpy(), v["hr_ecg"].to_numpy(), "resnet", CONFIGS,
                                 ckpt_dir=cache_dir() / "folds" / "resnet_hr_nested")
    np.save(cache_dir() / "deep_resnet_hr_nested.npy", out)
    tab = ROOT / "results" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).round(3).to_csv(tab / "deep_nested_tuning.csv", index=False)
    print("chosen config counts:", pd.Series([r["chosen"] for r in log]).value_counts().to_dict())


if __name__ == "__main__":
    main()
