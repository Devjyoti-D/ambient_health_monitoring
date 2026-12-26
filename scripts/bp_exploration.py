"""Step 10 (exploratory): R-peak to radar-pulse delay vs. blood pressure.

    python scripts/bp_exploration.py

Writes results/tables/bp_correlations.csv and results/figures/07_*.png, 08_*.png
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ahm import plotstyle  # noqa: E402
from ahm.pipeline import cache_dir, load_cached  # noqa: E402
from ahm.ptt import beat_table, recording_correlations, smooth  # noqa: E402
from ahm.report import SCENARIO_ORDER  # noqa: E402

C = plotstyle.COLORS
MIN_SBP_RANGE = 10.0  # mmHg; below this there is too little BP variation to correlate against


def main() -> None:
    plotstyle.apply()
    fig_dir, tab_dir = ROOT / "results" / "figures", ROOT / "results" / "tables"
    rows, beats = [], {}
    for f in sorted(cache_dir().glob("GDN*.npz")):
        d = load_cached(f)
        b = beat_table(d)
        beats[(d["subject"], d["scenario"])] = b
        rows.append(recording_correlations(b))
    r = pd.DataFrame(rows)
    r.round(3).to_csv(tab_dir / "bp_correlations.csv", index=False)

    use = r[(r.sbp_range >= MIN_SBP_RANGE) & r.r_rpat_sbp.notna()]
    summary = (use.groupby("scenario")
               .agg(recordings=("subject", "size"),
                    median_r_radar=("r_rpat_sbp", "median"),
                    frac_negative_radar=("r_rpat_sbp", lambda x: (x < 0).mean()),
                    median_r_fingerPAT=("r_bppat_sbp", "median"),
                    median_r_RR=("r_rr_sbp", "median"),
                    median_rpat_ms=("rpat_ms_median", "median"),
                    median_sbp_range=("sbp_range", "median"))
               .reindex(SCENARIO_ORDER).dropna(how="all"))
    summary.loc["All"] = [len(use), use.r_rpat_sbp.median(), (use.r_rpat_sbp < 0).mean(),
                          use.r_bppat_sbp.median(), use.r_rr_sbp.median(), use.rpat_ms_median.median(),
                          use.sbp_range.median()]
    summary.round(3).to_csv(tab_dir / "bp_summary_by_scenario.csv")
    with pd.option_context("display.width", 160):
        print(f"{len(r)} recordings, {len(use)} with SBP range >= {MIN_SBP_RANGE} mmHg\n")
        print(summary.round(3).to_string())

    # Paired posture comparison: is the R -> radar pulse delay longer when upright?
    from scipy.stats import wilcoxon

    piv = r.pivot_table(index="subject", columns="scenario", values="rpat_ms_median")
    lines = []
    for a, b in [("Resting", "TiltUp"), ("TiltDown", "TiltUp")]:
        p = piv[[a, b]].dropna()
        diff = p[b] - p[a]
        stat = wilcoxon(diff)
        lines.append({"comparison": f"{b} - {a}", "subjects": len(p), "median_diff_ms": diff.median(),
                      "iqr_low": diff.quantile(0.25), "iqr_high": diff.quantile(0.75),
                      "frac_longer": (diff > 0).mean(), "wilcoxon_p": stat.pvalue})
    posture = pd.DataFrame(lines)
    posture.round(4).to_csv(tab_dir / "rpat_posture.csv", index=False)
    print("\nR -> radar pulse delay by posture (paired per subject):")
    print(posture.round(4).to_string(index=False))

    # Figure: distribution of within-recording correlations
    fig, ax = plt.subplots(figsize=(10, 4))
    scen = [s for s in SCENARIO_ORDER if s in use.scenario.unique()]
    for k, s in enumerate(scen):
        w = use[use.scenario == s]
        jit = np.random.default_rng(k).uniform(-0.12, 0.12, len(w))
        ax.scatter(np.full(len(w), k - 0.18) + jit, w.r_rpat_sbp, s=18, color=C["radar"], alpha=0.8,
                   label="R → radar pulse" if k == 0 else None)
        ax.scatter(np.full(len(w), k + 0.18) + jit, w.r_bppat_sbp, s=18, color=C["bp"], alpha=0.8,
                   label="R → finger BP upstroke (contact)" if k == 0 else None)
    ax.axhline(0, color=C["muted"], lw=1)
    ax.set_xticks(range(len(scen)), [f"{s}\n(n={int((use.scenario == s).sum())})" for s in scen])
    ax.set(ylabel="Within-recording Pearson r\n(pulse arrival time vs SBP)", ylim=(-1, 1),
           title="Does pulse arrival time track systolic BP? (15-beat medians)")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "07_pat_sbp_correlations.png")
    plt.close(fig)

        # example: tilt recording with >= 95% usable BP beats and the largest SBP swing
    clean = use[(use.beats_bp_ok / use.beats >= 0.95) & use.scenario.isin(["TiltUp", "TiltDown"])]
    tilt = clean.sort_values("sbp_range", ascending=False)
    if len(tilt):
        ex = tilt.iloc[0]
        b = beats[(ex.subject, ex.scenario)]
        fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
        ax[0].plot(b.t, smooth(b.sbp), color=C["bp"])
        ax[0].set_ylabel("Systolic BP\n(mmHg)")
        ax[1].plot(b.t, 1e3 * smooth(b.rpat), color=C["radar"])
        ax[1].set_ylabel("R → radar pulse\n(ms)")
        ax[2].plot(b.t, 60 / smooth(b.rr), color=C["ecg"])
        ax[2].set_ylabel("Heart rate\n(bpm)")
        ax[2].set_xlabel("Time (s)")
        ax[0].set_title(f"{ex.subject} · {ex.scenario} · r(RPAT, SBP) = {ex.r_rpat_sbp:+.2f}  (15-beat medians)", loc="left")
        fig.align_ylabels(ax)
        fig.tight_layout()
        fig.savefig(fig_dir / "08_pat_bp_example.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
