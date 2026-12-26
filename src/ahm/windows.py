"""Build the window-level table: ECG reference HR, radar HR and quality features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .bp import bp_upstrokes
from .ecg import ecg_hr_windows, window_starts
from .filters import bandpass, heartbeat, respiration
from .pipeline import FS, cache_dir, load_cached
from .quality import WIDE_BAND, add_temporal_deviation, window_features
from .tracking import forward, viterbi, window_spectra

WIN_S = 10.0
STEP_S = 2.0
REF_AGREE_BPM = 5.0  # ECG and BP pulse rate must agree for a window to be scored
ECG_CV_MAX = 0.1     # ...or, where BP is unavailable, the ECG RR series must be regular


def recording_windows(d: dict, win_s: float = WIN_S, step_s: float = STEP_S) -> pd.DataFrame:
    disp = d["disp"].astype(float)
    heart = heartbeat(disp, FS)
    resp = respiration(disp, FS)
    wide = bandpass(disp, FS, WIDE_BAND, order=3)
    starts = window_starts(len(disp) / FS, win_s, step_s)
    ecg_hr, ecg_cv = ecg_hr_windows(d["r_times"], starts, win_s, return_cv=True)
    bp_hr = ecg_hr_windows(bp_upstrokes(d["bp"].astype(float), FS), starts, win_s)
    n = int(win_s * FS)
    rows = []
    for t0, ref, bref in zip(starts, ecg_hr, bp_hr):
        i0 = int(round(t0 * FS))
        f = window_features(disp[i0:i0 + n], heart[i0:i0 + n], resp[i0:i0 + n], FS, wide[i0:i0 + n])
        f.update(subject=d["subject"], scenario=d["scenario"], t_start=t0, hr_ecg=ref, hr_bp=bref)
        rows.append(f)
    df = pd.DataFrame(rows)
    df["ecg_rr_cv"] = ecg_cv
    df["temporal_dev"] = add_temporal_deviation(df["hr_spectral"].to_numpy())
    spec = window_spectra(heart, FS, starts, win_s)
    df["hr_viterbi"] = viterbi(spec)   # offline, whole recording
    df["hr_forward"] = forward(spec)   # causal, real-time capable
    df["track_dev"] = (df["hr_spectral"] - df["hr_viterbi"]).abs()
    return df


def build_table(files: list[Path] | None = None, out: Path | None = None) -> pd.DataFrame:
    files = files or sorted(cache_dir().glob("GDN*.npz"))
    df = pd.concat([recording_windows(load_cached(f)) for f in files], ignore_index=True)
    agree = (df["hr_ecg"] - df["hr_bp"]).abs() <= REF_AGREE_BPM
    no_bp_but_regular = df["hr_bp"].isna() & (df["ecg_rr_cv"] < ECG_CV_MAX)
    df["ref_ok"] = df["hr_ecg"].notna() & (agree | no_bp_but_regular)
    df["err"] = df["hr_spectral"] - df["hr_ecg"]
    df["abs_err"] = df["err"].abs()
    for m in ("viterbi", "forward"):
        df[f"err_{m}"] = df[f"hr_{m}"] - df["hr_ecg"]
    if out is not None:
        df.to_parquet(out) if out.suffix == ".parquet" else df.to_csv(out, index=False)
    return df
