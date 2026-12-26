"""Shared Matplotlib style so every figure in the project looks consistent."""

from __future__ import annotations

import matplotlib as mpl

# Colour-blind-checked categorical order; colours follow the signal, not the rank
COLORS = {
    "radar": "#257de0",     # blue
    "ecg": "#f47230",       # orange
    "bp": "#00b894",        # aqua
    "resp": "#6a4ce2",      # violet
    "heart": "#ec4647",     # red
    "accent": "#008a17",    # green
    "muted": "#8c8c8c",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def apply() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.size": 9.5,
        "axes.prop_cycle": mpl.cycler(color=[COLORS[k] for k in ("radar", "ecg", "bp", "resp", "heart", "accent")]),
    })
