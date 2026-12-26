"""Exploratory: does the ECG-to-radar pulse delay track blood pressure?

For each ECG R-peak, the matching mechanical pulse in the radar heartbeat
signal is located as the steepest rise (max velocity) within a search window
after the R-peak. The R-to-radar-pulse delay is a *pulse arrival time*
(RPAT): pre-ejection period + pulse transit time to the chest surface region
seen by the radar.

Caveats (stated in the write-up as well):
* It uses the ECG for timing, so it is **not contactless**.
* PAT includes the pre-ejection period, which itself changes with posture and
  sympathetic tone (e.g. during tilt), so PAT is not a pure transit time.
* 30 healthy subjects, within-recording correlations: an association, not a
  validated BP measurement.

Systolic BP per beat is the maximum of the (artefact-masked) continuous BP
between successive R-peaks. The Task Force Monitor BP signal contains
recalibration and clipping segments (flat lines, values around 190 mmHg or
higher); those beats are masked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .bp import bp_upstrokes
from .filters import bandpass
from .pipeline import FS

SEARCH_S = (0.05, 0.45)  # radar pulse expected 50-450 ms after the R-peak


def bp_artifact_mask(bp: np.ndarray, fs: float = FS, flat_s: float = 1.5, clip_mmhg: float = 185.0) -> np.ndarray:
    """True where the BP waveform is unusable: clipped, flat or non-physiological."""
    bp = np.asarray(bp, float)
    bad = (bp >= clip_mmhg) | (bp < 20) | ~np.isfinite(bp)
    n = int(flat_s * fs)
    roll = pd.Series(bp).rolling(n, center=True, min_periods=1)
    bad |= (roll.max() - roll.min()).to_numpy() < 3.0  # a beating BP waveform is never this flat
    # widen the mask a little around each bad stretch
    return median_filter(bad.astype(np.uint8), size=int(fs), mode="nearest").astype(bool) | bad


def _parabolic(y: np.ndarray, j: int) -> float:
    """Sub-sample offset of a peak at index j (100 Hz = 10 ms grid is too coarse for PAT)."""
    if 0 < j < len(y) - 1:
        a, b, c = y[j - 1], y[j], y[j + 1]
        den = a - 2 * b + c
        if den != 0:
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return 0.0


def beat_table(d: dict, band=(0.8, 10.0)) -> pd.DataFrame:
    """One row per cardiac cycle. ``band`` (0.8-10 Hz) was chosen for the lowest
    beat-to-beat RPAT jitter on resting data, without reference to BP."""
    disp = d["disp"].astype(float)
    bp = d["bp"].astype(float)
    r = d["r_times"]
    vel = np.gradient(bandpass(disp, FS, band, order=3)) * FS
    mask = bp_artifact_mask(bp)
    up = bp_upstrokes(bp, FS)
    rows = []
    for k in range(len(r) - 1):
        t0, t1 = r[k], r[k + 1]
        if not (0.3 < t1 - t0 < 2.0):
            continue
        i0, i1 = int((t0 + SEARCH_S[0]) * FS), int(min(t0 + SEARCH_S[1], t1) * FS)
        b0, b1 = int(t0 * FS), int(t1 * FS)
        if i1 <= i0 or b1 >= len(bp):
            continue
        seg = vel[i0:i1]
        # sign of the demodulated displacement is arbitrary: use the absolute velocity peak
        aseg = np.abs(seg)
        j = int(np.argmax(aseg))
        rpat = (i0 + j + _parabolic(aseg, j)) / FS - t0
        bp_ok = not mask[b0:b1].any()
        u = up[(up > t0) & (up < t1)]
        rows.append({"t": t0, "rr": t1 - t0, "rpat": rpat,
                     "sbp": bp[b0:b1].max() if bp_ok else np.nan,
                     "dbp": bp[b0:b1].min() if bp_ok else np.nan,
                     "bp_pat": (u[0] - t0) if (bp_ok and len(u)) else np.nan})
    df = pd.DataFrame(rows)
    df["subject"], df["scenario"] = d["subject"], d["scenario"]
    return df


def smooth(x: pd.Series, n: int = 15) -> pd.Series:
    return x.rolling(n, center=True, min_periods=max(3, n // 2)).median()


def recording_correlations(beats: pd.DataFrame, n_smooth: int = 15) -> dict:
    b = beats.copy()
    for c in ("rpat", "sbp", "bp_pat"):
        b[c + "_s"] = smooth(b[c], n_smooth)
    ok = b[["rpat_s", "sbp_s"]].notna().all(axis=1)
    okf = b[["bp_pat_s", "sbp_s"]].notna().all(axis=1)
    return {
        "subject": b["subject"].iat[0], "scenario": b["scenario"].iat[0],
        "beats": len(b), "beats_bp_ok": int(ok.sum()),
        "rpat_ms_median": 1e3 * b["rpat"].median(),
        "rpat_ms_iqr": 1e3 * (b["rpat"].quantile(0.75) - b["rpat"].quantile(0.25)),
        "sbp_range": b.loc[ok, "sbp_s"].max() - b.loc[ok, "sbp_s"].min() if ok.any() else np.nan,
        "r_rpat_sbp": np.corrcoef(b.loc[ok, "rpat_s"], b.loc[ok, "sbp_s"])[0, 1] if ok.sum() > 30 else np.nan,
        "r_bppat_sbp": np.corrcoef(b.loc[okf, "bp_pat_s"], b.loc[okf, "sbp_s"])[0, 1] if okf.sum() > 30 else np.nan,
        "r_rr_sbp": np.corrcoef(b.loc[ok, "rr"].rolling(n_smooth, center=True, min_periods=3).median().fillna(b.loc[ok, "rr"]),
                                b.loc[ok, "sbp_s"])[0, 1] if ok.sum() > 30 else np.nan,
    }
