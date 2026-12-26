"""Signal-quality features for radar heart-rate windows.

Every feature is computed from the radar signal alone (no ECG), so the
quality score can be used in a genuinely contactless setting:

``peak_prominence``  heart-band spectral peak power / median heart-band power (dB)
``peak_fraction``    share of heart-band power within +/-0.1 Hz of the peak
``second_peak_ratio``  power of the strongest competing peak (>0.15 Hz away) / main peak
``spec_entropy``     normalised spectral entropy of the heart band (1 = flat/noise)
``resp_harmonic_dist``  distance (Hz) from the HR peak to the nearest breathing harmonic
``jump_score``       max |sample-to-sample step| of the displacement / its median (motion)
``disp_range_mm``    peak-to-peak displacement in the window (large = body movement)
``heart_kurtosis``   kurtosis of the heartbeat-band signal (spiky = artefact)
``spec_peak_agree``  |spectral HR - peak-count HR| (bpm)
``temporal_dev``     |HR - median HR of the neighbouring windows| (bpm)
``sub_ratio``        power at half the detected rate / power at the rate (wide band):
                     high when the estimate has locked onto the 2nd harmonic
``harm2_ratio``      power at twice the detected rate / power at the rate
``low_heart_ratio``  power in 0.55-0.8 Hz / power in the heart band (very slow hearts)
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .filters import HEART_BAND, RESP_BAND
from .radar_hr import peak_hr, spectral_hr, spectrum

FEATURES = [
    "peak_prominence", "peak_fraction", "second_peak_ratio", "spec_entropy",
    "resp_harmonic_dist", "jump_score", "disp_range_mm", "heart_kurtosis",
    "spec_peak_agree", "temporal_dev", "sub_ratio", "harm2_ratio", "low_heart_ratio",
]

WIDE_BAND = (0.4, 3.5)


def _harmonic_features(wide: np.ndarray, fs: float, f_peak: float) -> dict:
    f, p = spectrum(wide, fs)

    def pw(fc: float, bw: float = 0.06) -> float:
        m = np.abs(f - fc) <= bw
        return float(p[m].max()) if m.any() else 0.0

    ppk = pw(f_peak) + 1e-30
    hb = (f >= 0.8) & (f <= 3.0)
    return {"sub_ratio": pw(f_peak / 2) / ppk, "harm2_ratio": pw(2 * f_peak) / ppk,
            "low_heart_ratio": float(p[(f > 0.55) & (f < 0.8)].sum() / (p[hb].sum() + 1e-30))}


def window_features(disp: np.ndarray, heart: np.ndarray, resp: np.ndarray, fs: float,
                    wide: np.ndarray | None = None) -> dict:
    f, p = spectrum(heart, fs)
    m = (f >= HEART_BAND[0]) & (f <= HEART_BAND[1])
    fb, pb = f[m], p[m]
    k = int(np.argmax(pb))
    fpk = fb[k]
    near = np.abs(fb - fpk) <= 0.1
    far = np.abs(fb - fpk) > 0.15
    pn = pb / pb.sum()

    hr_spec = spectral_hr(heart, fs)
    hr_peak = peak_hr(heart, fs)

    fr = spectral_hr(resp, fs, band=RESP_BAND) / 60.0
    harmonics = fr * np.arange(2, 12)

    step = np.abs(np.diff(disp))
    harm = _harmonic_features(wide, fs, hr_spec / 60.0) if wide is not None else {}
    out = {
        "hr_spectral": hr_spec,
        "hr_peaks": hr_peak,
        "resp_rate": 60.0 * fr,
        "peak_prominence": 10 * np.log10(pb[k] / (np.median(pb) + 1e-30)),
        "peak_fraction": float(pb[near].sum() / pb.sum()),
        "second_peak_ratio": float(pb[far].max() / pb[k]) if far.any() else 0.0,
        "spec_entropy": float(-(pn * np.log(pn + 1e-30)).sum() / np.log(len(pn))),
        "resp_harmonic_dist": float(np.min(np.abs(harmonics - fpk))),
        "jump_score": float(step.max() / (np.median(step) + 1e-12)),
        "disp_range_mm": float(np.ptp(disp) * 1e3),
        "heart_kurtosis": float(stats.kurtosis(heart)),
        "spec_peak_agree": float(abs(hr_spec - hr_peak)) if np.isfinite(hr_peak) else 60.0,
    }
    out.update(harm)
    return out


def add_temporal_deviation(hr: np.ndarray, half_width: int = 5) -> np.ndarray:
    """|HR - median of the neighbouring windows (excluding itself)| within one recording."""
    out = np.zeros_like(hr)
    n = len(hr)
    for i in range(n):
        lo, hi = max(0, i - half_width), min(n, i + half_width + 1)
        nb = np.r_[hr[lo:i], hr[i + 1:hi]]
        nb = nb[np.isfinite(nb)]
        out[i] = abs(hr[i] - np.median(nb)) if nb.size else 0.0
    return out
