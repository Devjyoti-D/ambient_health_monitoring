"""Produce the evaluation tables and figures from the scored windows.

    python scripts/make_report.py

Reads results/cache/window_scores.csv and writes results/tables/*.csv and
results/figures/*.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ahm import plotstyle, report  # noqa: E402
from ahm.pipeline import cache_dir  # noqa: E402

ACCEPT_THRESHOLD = 0.5  # P(good) from the primary model; fixed a priori, not tuned on test data


def main() -> None:
    plotstyle.apply()
    fig_dir, tab_dir = ROOT / "results" / "figures", ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    v = pd.read_csv(cache_dir() / "window_scores.csv")
    methods = [m for m in report.METHOD_LABELS if m in v.columns]
    if "score_ens" not in v.columns and "score_cnn" in v.columns:
        v["score_ens"] = 0.5 * (v["score_gbm"] + v["score_cnn"])
    methods = [m for m in report.METHOD_LABELS if m in v.columns]
    primary = "score_ens" if "score_ens" in v.columns else "score_gbm"
    accept = v[primary] >= ACCEPT_THRESHOLD

    mt = report.method_table(v, methods)
    sc = report.scenario_table(v, accept)
    st = report.subject_table(v, accept)
    curves = report.fig_rejection(v, methods, fig_dir / "02_rejection_tradeoff.png")
    ba = report.fig_bland_altman(v, accept, fig_dir / "03_bland_altman.png")
    report.fig_scatter(v, accept, fig_dir / "04_radar_vs_ecg_hr.png")
    report.fig_subjects(st, fig_dir / "05_per_subject_error.png")
    report.fig_scenarios(sc, fig_dir / "06_per_scenario.png")

    mt.round(3).to_csv(tab_dir / "quality_methods.csv", index=False)
    sc.round(3).to_csv(tab_dir / "per_scenario.csv", index=False)
    st.round(3).to_csv(tab_dir / "per_subject.csv", index=False)
    ba.round(3).to_csv(tab_dir / "bland_altman.csv", index=False)
    curves.round(4).to_csv(tab_dir / "rejection_curves.csv", index=False)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(mt.round(3).to_string(index=False), "\n")
        print(sc.round(3).to_string(index=False), "\n")
        print(ba.round(2).to_string(index=False), "\n")
        print(st.round(2).to_string(index=False))
    (tab_dir / "summary.json").write_text(json.dumps({
        "primary_method": report.METHOD_LABELS[primary], "accept_threshold": ACCEPT_THRESHOLD,
        "windows": int(len(v)), "subjects": int(v.subject.nunique()),
        "kept": float(accept.mean()),
        "mae_all": float(v.abs_err.mean()), "mae_kept": float(v.loc[accept, "abs_err"].mean()),
    }, indent=2))


if __name__ == "__main__":
    main()
