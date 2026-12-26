"""Heart-rate estimation from the radar heartbeat signal.

Two estimators per window:

* ``spectral``: the frequency of the strongest peak of a Hann-windowed,
  zero-padded periodogram inside the heart band, refined by parabolic
  interpolation of the log-power around the peak.
* ``peaks``: count the pulses in the band-passed signal (minimum distance set
  by the highest plausible heart rate) and use the mean inter-peak interval.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .filters import HEART_BAND


def spectrum(x: np.ndarray, fs: float, nfft_min: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float) - np.mean(x)
    w = np.hanning(len(x))
    nfft = max(nfft_min, 1 << int(np.ceil(np.log2(len(x)))))
    p = np.abs(np.fft.rfft(x * w, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    return f, p


def spectral_hr(x: np.ndarray, fs: float, band=HEART_BAND) -> float:
    f, p = spectrum(x, fs)
    m = (f >= band[0]) & (f <= band[1])
    fb, pb = f[m], p[m]
    k = int(np.argmax(pb))
    if 0 < k < len(pb) - 1:  # parabolic interpolation on log power
        a, b, c = np.log(pb[k - 1:k + 2] + 1e-30)
        delta = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        fpk = fb[k] + delta * (fb[1] - fb[0])
    else:
        fpk = fb[k]
    return 60.0 * fpk


def peak_hr(x: np.ndarray, fs: float, max_bpm: float = 180.0) -> float:
    x = np.asarray(x, float)
    dist = int(fs * 60.0 / max_bpm)
    prom = 0.3 * np.std(x)
    pk, _ = signal.find_peaks(x, distance=max(dist, 1), prominence=prom)
    if len(pk) < 3:
        return np.nan
    return 60.0 * fs / np.mean(np.diff(pk))


def radar_hr_windows(heart: np.ndarray, fs: float, starts: np.ndarray, win_s: float,
                     method: str = "spectral") -> np.ndarray:
    n = int(round(win_s * fs))
    fn = spectral_hr if method == "spectral" else peak_hr
    out = np.full(len(starts), np.nan)
    for k, t0 in enumerate(starts):
        i0 = int(round(t0 * fs))
        seg = heart[i0:i0 + n]
        if len(seg) == n:
            out[k] = fn(seg, fs)
    return out
