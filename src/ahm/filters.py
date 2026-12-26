"""Filtering helpers: decimation and zero-phase band-pass filters.

Breathing moves the chest by several millimetres at 0.1-0.5 Hz (6-30 breaths
per minute); the heartbeat adds a pulse of tens of micrometres at
0.8-3 Hz (48-180 bpm). The two are separated with Butterworth band-pass filters
applied forwards and backwards (zero phase), so peak timing is preserved,
which matters later for pulse-transit-time estimates.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

RESP_BAND = (0.1, 0.5)
HEART_BAND = (0.8, 3.0)


def decimate_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Anti-aliased integer-factor decimation (e.g. 2000 Hz -> 100 Hz)."""
    factor = fs_in / fs_out
    if abs(factor - round(factor)) > 1e-9:
        raise ValueError(f"Non-integer decimation factor {factor}")
    factor = int(round(factor))
    if factor == 1:
        return np.asarray(x, float)
    # Decimate in stages of <= 10 as recommended for IIR anti-alias filters
    y = np.asarray(x, float)
    for f in _factorise(factor):
        y = signal.decimate(y, f, ftype="iir", zero_phase=True)
    return y


def _factorise(n: int) -> list[int]:
    out, rest = [], n
    for f in (10, 5, 4, 2, 3):
        while rest % f == 0 and rest > 1:
            out.append(f)
            rest //= f
    if rest > 1:
        out.append(rest)
    return out


def bandpass(x: np.ndarray, fs: float, band: tuple[float, float], order: int = 4) -> np.ndarray:
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def respiration(x: np.ndarray, fs: float, band=RESP_BAND) -> np.ndarray:
    return bandpass(x, fs, band, order=2)


def heartbeat(x: np.ndarray, fs: float, band=HEART_BAND) -> np.ndarray:
    return bandpass(x, fs, band, order=4)
