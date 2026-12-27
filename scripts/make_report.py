"""Produce the evaluation tables and figures.

    python scripts/make_report.py

Inputs: results/cache/window_scores.csv (quality scores, scripts/score_quality.py) and
results/cache/deep_<arch>_hr.npy (deep HR models, scripts/deep_models.py).

Two analyses:
1. Quality methods for the classic spectral estimator (02_rejection_tradeoff, quality_methods.csv).
2. Heart-rate estimators (09_hr_estimators, hr_estimators.csv) and the primary system:
   the deep ensemble with label-free confidence gating (03-06, per_scenario/per_subject/bland_altman).
   Without deep outputs, the primary system falls back to spectral HR + the best quality model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ahm import hr_report, plotstyle, report  # noqa: E402
from ahm.pipeline import cache_dir  # noqa: E402

QUALITY_THRESHOLD = 0.5  # P(good) for the spectral fallback; fixed a priori


def main() -> None:
    plotstyle.apply()
    fig_dir, tab_dir = ROOT / "results" / "figures", ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    v = pd.read_csv(cache_dir() / "window_scores.csv")
    tracks = pd.read_csv(cache_dir() / "windows.csv")
    tracks = tracks[tracks["ref_ok"]].reset_index(drop=True)
    assert (tracks["t_start"].to_numpy() == v["t_start"].to_numpy()).all()
    for c in ("hr_viterbi", "hr_forward"):
        v[c] = tracks[c]

    rq = cache_dir() / "deep_resnet_quality.npy"
    if rq.exists():  # ResNet quality classifier from scripts/deep_models.py
        v["score_resnet"] = np.load(rq)
        v["score_lgbm_resnet"] = 0.5 * (v["score_lgbm"] + v["score_resnet"])

    # 1. quality methods for the spectral estimator
    methods = [m for m in report.METHOD_LABELS if m in v.columns]
    mt = report.method_table(v, methods)
    curves = report.fig_rejection(v, methods, fig_dir / "02_rejection_tradeoff.png")
    mt.round(3).to_csv(tab_dir / "quality_methods.csv", index=False)
    curves.round(4).to_csv(tab_dir / "rejection_curves.csv", index=False)
    best_q = "score_lgbm_resnet" if "score_lgbm_resnet" in v else ("score_ens" if "score_ens" in v else "score_gbm")

    # 2. heart-rate estimators
    archs = hr_report.add_deep_estimates(v)
    est = {"Spectral peak + " + report.METHOD_LABELS[best_q].replace(" (LOSO)", ""): ("hr_spectral", best_q),
           "Viterbi tracking (offline)": ("hr_viterbi", None),
           "Forward tracking (causal)": ("hr_forward", None)}
    for a in archs:
        est[f"{hr_report.DEEP_LABELS[a]} HR (own confidence)"] = (f"hr_deep_{a}", f"conf_deep_{a}")
    if "hr_deep_ens" in v:
        est["Deep ensemble HR (own confidence)"] = ("hr_deep_ens", "conf_deep_ens")
    est_table = dict(est)
    if "hr_deep_resnet_nested" in v:
        est_table["ResNet-1D HR, nested-tuned (own confidence)"] = ("hr_deep_resnet_nested", "conf_deep_resnet_nested")
    et = hr_report.estimator_table(v, est_table)
    et.round(3).to_csv(tab_dir / "hr_estimators.csv", index=False)
    hr_report.fig_estimators(v, est, fig_dir / "09_hr_estimators.png")

    # primary system
    if "hr_deep_ens" in v or archs:
        key = "ens" if "hr_deep_ens" in v else archs[0]
        hr_col, conf_col = f"hr_deep_{key}", f"conf_deep_{key}"
        accept = hr_report.label_free_accept(v, conf_col)
        primary = f"Deep {'ensemble' if key == 'ens' else hr_report.DEEP_LABELS[key]} HR, " \
                  f"reject lowest-confidence {int(hr_report.REJECT_FRACTION * 100)}% (label-free threshold)"
    else:
        hr_col, accept = "hr_spectral", v[best_q] >= QUALITY_THRESHOLD
        primary = f"Spectral HR + {report.METHOD_LABELS[best_q]} >= {QUALITY_THRESHOLD}"
    w = hr_report.as_primary(v, hr_col)
    sc = report.scenario_table(w, accept)
    st = report.subject_table(w, accept)
    ba = report.fig_bland_altman(w, accept, fig_dir / "03_bland_altman.png")
    report.fig_scatter(w, accept, fig_dir / "04_radar_vs_ecg_hr.png")
    report.fig_subjects(st, fig_dir / "05_per_subject_error.png")
    report.fig_scenarios(sc, fig_dir / "06_per_scenario.png")
    sc.round(3).to_csv(tab_dir / "per_scenario.csv", index=False)
    st.round(3).to_csv(tab_dir / "per_subject.csv", index=False)
    ba.round(3).to_csv(tab_dir / "bland_altman.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(mt.round(3).to_string(index=False), "\n")
        print(et.round(3).to_string(index=False), "\n")
        print("PRIMARY:", primary)
        print(sc.round(3).to_string(index=False), "\n")
        print(ba.round(2).to_string(index=False), "\n")
        print(st.round(2).to_string(index=False))
    (tab_dir / "summary.json").write_text(json.dumps({
        "primary_system": primary, "windows": int(len(v)), "subjects": int(v.subject.nunique()),
        "deep_architectures": archs, "kept": float(accept.mean()),
        "mae_all": float(w.abs_err.mean()), "mae_kept": float(w.loc[accept, "abs_err"].mean()),
        "within5_kept": float((w.loc[accept, "abs_err"] < 5).mean()),
        "spectral_mae_all": float(v.abs_err.mean()),
    }, indent=2))


if __name__ == "__main__":
    main()
