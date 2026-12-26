"""Continuous blood-pressure waveform: beat detection.

Systolic upstrokes are found as peaks of dP/dt. The BP waveform has a strong
dicrotic wave that also has a positive slope, so a fixed threshold counts many
beats twice. Instead, a peak is kept only if its slope is at least half of the
largest slope in the surrounding 3 s, with a 0.3 s refractory period.

The BP pulse rate gives a second, independent contact reference to
cross-check the ECG R-peak detection.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

from .filters import bandpass


def bp_upstrokes(bp: np.ndarray, fs: float, frac: float = 0.5, refractory_s: float = 0.3) -> np.ndarray:
    """Times (s) of the steepest systolic upstroke of each beat."""
    x = bandpass(np.asarray(bp, float), fs, (0.5, 10.0), order=2)
    dx = np.gradient(x) * fs
    env = maximum_filter1d(dx, int(3 * fs))
    pk, _ = signal.find_peaks(dx, distance=max(1, int(refractory_s * fs)))
    return pk[dx[pk] > frac * env[pk]] / fs
