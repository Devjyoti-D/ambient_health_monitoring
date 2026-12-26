"""Per-recording preprocessing with an on-disk cache.

The expensive steps (2 kHz demodulation, ECG R-peak detection) run once per
recording. The results are stored as a small .npz file so the window-level
analysis can be re-run in seconds:

* ``disp``     radar chest displacement at 100 Hz (metres)
* ``r_times``  ECG R-peak times (s), from ``tfm_ecg1``, or from ``tfm_ecg2`` if
               lead 1 gives an implausible beat count
* ``bp``       continuous blood pressure at 100 Hz (mmHg)
* ``markers``  intervention marker times (s): drops of the marker line to ~0 V
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .demod import demodulate
from .ecg import detect_r_peaks
from .filters import decimate_to
from .io import load_recording

FS = 100.0  # working rate for all radar analysis


def cache_dir() -> Path:
    d = Path(os.environ.get("AHM_CACHE_DIR", Path(__file__).resolve().parents[2] / "results" / "cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _marker_times(x: np.ndarray | None, fs: float | None, thresh: float = 1.0) -> np.ndarray:
    if x is None or fs is None:
        return np.empty(0)
    low = x < thresh
    onsets = np.flatnonzero(low[1:] & ~low[:-1]) + 1
    return onsets / fs


def _rr_score(r_times: np.ndarray) -> float:
    """Fraction of RR intervals that are physiologically plausible and locally regular."""
    rr = np.diff(r_times)
    if len(rr) < 10:
        return 0.0
    med = np.median(rr)
    return float(np.mean((rr > 0.3) & (rr < 2.0) & (np.abs(rr - med) < 0.35 * med)))


def preprocess(path: str | Path, force: bool = False) -> Path:
    path = Path(path)
    out = cache_dir() / (path.stem + ".npz")
    if out.exists() and not force:
        return out
    rec = load_recording(path)
    disp, ell = demodulate(rec.radar_i, rec.radar_q)
    disp = decimate_to(disp, rec.fs_radar, FS).astype(np.float32)

    r1 = detect_r_peaks(rec.ecg1, rec.fs_ecg)
    s1 = _rr_score(r1)
    lead = 1
    r_times = r1
    if s1 < 0.9 and np.isfinite(rec.ecg2).all():
        r2 = detect_r_peaks(rec.ecg2, rec.fs_ecg)
        if _rr_score(r2) > s1:
            r_times, lead = r2, 2

    bp = decimate_to(rec.bp, rec.fs_bp, FS).astype(np.float32) if rec.fs_bp != FS else rec.bp.astype(np.float32)
    np.savez_compressed(
        out, disp=disp, r_times=r_times, bp=bp,
        markers=_marker_times(rec.intervention, rec.fs_intervention),
        subject=rec.subject, scenario=rec.scenario, duration=rec.duration_s,
        ecg_lead=lead, ecg_rr_score=_rr_score(r_times),
        ellipse=np.array([ell.xc, ell.yc, ell.a, ell.b, ell.theta]),
    )
    return out


def load_cached(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("subject", "scenario"):
        d[k] = str(d[k])
    for k in ("duration", "ecg_rr_score"):
        d[k] = float(d[k])
    d["ecg_lead"] = int(d["ecg_lead"])
    return d
