"""Reference heart rate from the Task Force Monitor ECG.

R-peaks are detected with NeuroKit2 and turned into a heart rate per sliding
window. This is the ground truth the radar estimate is compared against.
"""

from __future__ import annotations

import warnings

import numpy as np

from .filters import decimate_to

ECG_FS_WORK = 500.0  # NeuroKit2 is accurate and much faster at 500 Hz than at 2 kHz


def detect_r_peaks(ecg: np.ndarray, fs: float, method: str = "neurokit") -> np.ndarray:
    """Return R-peak times in seconds."""
    import neurokit2 as nk

    x = np.nan_to_num(np.asarray(ecg, float))
    fs_work = fs
    if fs > ECG_FS_WORK and (fs / ECG_FS_WORK).is_integer():
        x = decimate_to(x, fs, ECG_FS_WORK)
        fs_work = ECG_FS_WORK
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(x, sampling_rate=fs_work, method=method)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs_work, method=method, correct_artifacts=True)
    peaks = np.asarray(info["ECG_R_Peaks"], int)
    return peaks / fs_work


def window_starts(duration_s: float, win_s: float, step_s: float) -> np.ndarray:
    return np.arange(0.0, duration_s - win_s + 1e-9, step_s)


def ecg_hr_windows(r_times: np.ndarray, starts: np.ndarray, win_s: float,
                   rr_range=(0.3, 2.0), return_cv: bool = False):
    """Heart rate (bpm) in each window from the RR intervals that lie inside it.

    Implausible RR intervals (outside 30-200 bpm) are dropped. Windows with
    fewer than 3 valid intervals are returned as NaN. With ``return_cv`` the
    coefficient of variation of the RR intervals is returned as well; a
    detector that alternates between R- and T-waves gives a high CV.
    """
    rr = np.diff(r_times)
    rr_mid = r_times[1:]
    ok = (rr > rr_range[0]) & (rr < rr_range[1])
    rr, rr_mid = rr[ok], rr_mid[ok]
    hr = np.full(len(starts), np.nan)
    cv = np.full(len(starts), np.nan)
    for k, t0 in enumerate(starts):
        m = (rr_mid > t0) & (rr_mid - rr >= t0) & (rr_mid <= t0 + win_s)
        if m.sum() >= 3:
            hr[k] = 60.0 / rr[m].mean()
            cv[k] = rr[m].std() / rr[m].mean()
    return (hr, cv) if return_cv else hr
