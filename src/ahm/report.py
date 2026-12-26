"""Tables and figures for the evaluation (Steps 8-9)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import plotstyle
from .sqi import GOOD_BPM, rejection_curve, summary_at

C = plotstyle.COLORS
SCENARIO_ORDER = ["Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown"]
METHOD_LABELS = {
    "score_rule": "Rule-based SQI (untrained)",
    "score_logreg": "Logistic regression (LOSO)",
    "score_gbm": "Gradient boosting (LOSO)",
    "score_cnn": "1-D CNN (LOSO)",
    "score_ens": "GBM + CNN ensemble (LOSO)",
    "score_lgbm": "LightGBM (LOSO)",
    "score_resnet": "ResNet-1D (LOSO)",
    "score_lgbm_resnet": "LightGBM + ResNet ensemble (LOSO)",
}
METHOD_COLORS = {"score_rule": C["resp"], "score_logreg": C["bp"], "score_gbm": C["radar"], "score_cnn": C["ecg"], "score_ens": C["heart"],
                 "score_lgbm": C["accent"], "score_resnet": "#f2a600", "score_lgbm_resnet": "#ee7fac"}


def _metrics(e: np.ndarray) -> dict:
    e = np.asarray(e, float)
    if e.size == 0:
        return {"mae": np.nan, "median_ae": np.nan, "rmse": np.nan, "within5": np.nan}
    return {"mae": np.mean(np.abs(e)), "median_ae": np.median(np.abs(e)),
            "rmse": np.sqrt(np.mean(e ** 2)), "within5": np.mean(np.abs(e) < GOOD_BPM)}


def method_table(v: pd.DataFrame, methods: list[str], coverages=(0.8, 0.6, 0.4)) -> pd.DataFrame:
    """Compare quality methods at matched coverage (same share of windows kept)."""
    y = (v["abs_err"] < GOOD_BPM).astype(int)
    rows = [{"method": "No rejection", "auc": np.nan, "mae_100": v["abs_err"].mean(),
             "within5_100": (v["abs_err"] < GOOD_BPM).mean()}]
    for m in methods:
        curve = rejection_curve(v[m].to_numpy(), v["abs_err"].to_numpy())
        row = {"method": METHOD_LABELS[m], "auc": roc_auc_score(y, v[m])}
        for c in coverages:
            pt = summary_at(curve, c)
            row[f"mae_{int(c * 100)}"] = pt["mae"]
            row[f"within5_{int(c * 100)}"] = pt["within5"]
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_table(v: pd.DataFrame, accept: pd.Series) -> pd.DataFrame:
    rows = []
    for s in SCENARIO_ORDER + ["All"]:
        w = v if s == "All" else v[v["scenario"] == s]
        a = accept.loc[w.index]
        allm, accm = _metrics(w["err"]), _metrics(w.loc[a, "err"])
        rows.append({"scenario": s, "subjects": w["subject"].nunique(), "windows": len(w),
                     "MAE_all": allm["mae"], "within5_all": allm["within5"],
                     "kept": a.mean(), "MAE_kept": accm["mae"], "median_AE_kept": accm["median_ae"],
                     "within5_kept": accm["within5"],
                     "r_kept": np.corrcoef(w.loc[a, "hr_spectral"], w.loc[a, "hr_ecg"])[0, 1] if a.sum() > 2 else np.nan})
    return pd.DataFrame(rows)


def subject_table(v: pd.DataFrame, accept: pd.Series) -> pd.DataFrame:
    rows = []
    for s, w in v.groupby("subject"):
        a = accept.loc[w.index]
        rows.append({"subject": s, "scenarios": w["scenario"].nunique(), "windows": len(w),
                     "mean_hr_ecg": w["hr_ecg"].mean(),
                     "MAE_all": _metrics(w["err"])["mae"], "kept": a.mean(),
                     "MAE_kept": _metrics(w.loc[a, "err"])["mae"],
                     "within5_kept": _metrics(w.loc[a, "err"])["within5"]})
    return pd.DataFrame(rows)


def bland_altman_stats(radar: np.ndarray, ref: np.ndarray) -> dict:
    """Classic limits of agreement plus percentile limits, which are more honest when
    the differences are heavy-tailed (a few gross harmonic errors). Windows overlap and
    repeat within subjects, so the limits describe windows, not independent people."""
    d = radar - ref
    bias, sd = d.mean(), d.std(ddof=1)
    return {"n": len(d), "bias": bias, "median_diff": np.median(d), "sd": sd,
            "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "p2.5": np.percentile(d, 2.5), "p97.5": np.percentile(d, 97.5)}


# ---------------------------------------------------------------- figures

def fig_rejection(v: pd.DataFrame, methods: list[str], path: Path) -> pd.DataFrame:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    curves = []
    for m in methods:
        c = rejection_curve(v[m].to_numpy(), v["abs_err"].to_numpy())
        c["method"] = m
        curves.append(c)
        ax[0].plot(c["kept"] * 100, c["mae"], color=METHOD_COLORS[m], lw=2, label=METHOD_LABELS[m])
        ax[1].plot(c["kept"] * 100, c["within5"] * 100, color=METHOD_COLORS[m], lw=2, label=METHOD_LABELS[m])
    rnd = rejection_curve(np.random.default_rng(0).random(len(v)), v["abs_err"].to_numpy())
    for a, col in zip(ax, ["mae", "within5"]):
        a.plot(rnd["kept"] * 100, rnd[col] * (100 if col == "within5" else 1), color=C["muted"], lw=1.2, ls="--",
               label="Random rejection")
        a.set_xlabel("Windows kept (%)")
        a.invert_xaxis()
    ax[0].set(ylabel="Mean absolute error (bpm)", title="Error falls as low-quality windows are rejected")
    ax[1].set(ylabel="Windows within ±5 bpm of ECG (%)", title="…but fewer windows are kept")
    ax[0].set_ylim(bottom=0)
    ax[1].legend(loc="lower right", bbox_to_anchor=(1.0, 0.13))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return pd.concat(curves + [rnd.assign(method="random")], ignore_index=True)


def fig_bland_altman(v: pd.DataFrame, accept: pd.Series, path: Path) -> pd.DataFrame:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    stats = []
    for a, (lab, w) in zip(ax, [("All reference-valid windows", v), ("Quality-accepted windows", v[accept])]):
        mean = 0.5 * (w["hr_spectral"] + w["hr_ecg"])
        diff = w["hr_spectral"] - w["hr_ecg"]
        st = bland_altman_stats(w["hr_spectral"].to_numpy(), w["hr_ecg"].to_numpy())
        st["set"] = lab
        stats.append(st)
        a.scatter(mean, diff, s=3, alpha=0.15, color=C["radar"], linewidths=0, rasterized=True)
        a.axhline(st["bias"], color=C["ecg"], lw=1.5)
        for y in (st["loa_low"], st["loa_high"]):
            a.axhline(y, color=C["ecg"], lw=1, ls="--")
        for y in (st["p2.5"], st["p97.5"]):
            a.axhline(y, color=C["resp"], lw=1, ls=":")
        a.text(0.99, 0.97, f"bias {st['bias']:+.2f} bpm\n1.96 SD LoA {st['loa_low']:+.1f} to {st['loa_high']:+.1f}\n"
               f"2.5–97.5 pct {st['p2.5']:+.1f} to {st['p97.5']:+.1f}\nn = {st['n']:,} windows",
               transform=a.transAxes, ha="right", va="top", fontsize=8.5, color=plotstyle.TEXT)
        a.set(xlabel="Mean of radar and ECG HR (bpm)", title=lab)
    ax[0].set_ylabel("Radar − ECG HR (bpm)")
    ax[0].set_ylim(-60, 80)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame(stats)


def fig_scatter(v: pd.DataFrame, accept: pd.Series, path: Path) -> None:
    """Main figure: radar HR against ECG HR, coloured by acceptance."""
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    rej, acc = v[~accept], v[accept]
    ax.scatter(rej["hr_ecg"], rej["hr_spectral"], s=3, alpha=0.18, color=C["muted"], linewidths=0,
               rasterized=True, label=f"rejected ({len(rej) / len(v):.0%})")
    ax.scatter(acc["hr_ecg"], acc["hr_spectral"], s=3, alpha=0.25, color=C["radar"], linewidths=0,
               rasterized=True, label=f"accepted ({len(acc) / len(v):.0%})")
    lim = (40, 150)
    ax.plot(lim, lim, color=C["ecg"], lw=1.2, label="identity")
    ax.fill_between(lim, np.array(lim) - 5, np.array(lim) + 5, color=C["ecg"], alpha=0.08, label="±5 bpm")
    ax.set(xlim=lim, ylim=lim, xlabel="ECG heart rate (bpm)", ylabel="Radar heart rate (bpm)", aspect="equal",
           title="Contactless radar HR vs ECG, unseen subjects")
    leg = ax.legend(loc="upper left", markerscale=4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_subjects(st: pd.DataFrame, path: Path) -> None:
    st = st.sort_values("MAE_kept")
    x = np.arange(len(st))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(x - 0.2, st["MAE_all"], width=0.4, color=C["muted"], label="all windows")
    ax.bar(x + 0.2, st["MAE_kept"], width=0.4, color=C["radar"], label="quality-accepted")
    ax.set_xticks(x, st["subject"].str.replace("GDN00", ""), fontsize=8)
    ax.set(xlabel="Subject (GDN00xx), each held out in turn", ylabel="MAE (bpm)",
           title="Per-subject error, leave-one-subject-out")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_scenarios(sc: pd.DataFrame, path: Path) -> None:
    s = sc[sc["scenario"] != "All"]
    x = np.arange(len(s))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(x - 0.2, s["MAE_all"], width=0.4, color=C["muted"], label="all windows")
    ax[0].bar(x + 0.2, s["MAE_kept"], width=0.4, color=C["radar"], label="quality-accepted")
    ax[0].set_xticks(x, [f"{a}\n(n={b})" for a, b in zip(s["scenario"], s["subjects"])])
    ax[0].set(ylabel="MAE (bpm)", title="Error by scenario")
    ax[0].legend(loc="upper left")
    ax[1].bar(x, s["kept"] * 100, width=0.5, color=C["bp"])
    ax[1].set_xticks(x, s["scenario"])
    ax[1].set(ylabel="Windows accepted (%)", title="Coverage by scenario", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
