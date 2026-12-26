"""Heart-rate tracking across windows (hidden-Markov / Viterbi).

Picking the spectral peak of every window independently ignores the fact that
heart rate changes slowly: between windows 2 s apart it rarely moves by more
than a few bpm. Here each window's normalised heart-band spectrum is treated
as an emission likelihood over an HR grid, and a Gaussian random-walk
transition (sigma ``step_bpm``) links consecutive windows.

* ``viterbi``  offline: best path through the whole recording (uses future windows)
* ``forward``  causal: forward-filtered posterior, usable in real time
"""

from __future__ import annotations

import numpy as np

from .filters import HEART_BAND
from .radar_hr import spectrum

GRID = np.arange(48.0, 180.5, 0.5)  # bpm


def window_spectra(heart: np.ndarray, fs: float, starts: np.ndarray, win_s: float) -> np.ndarray:
    """(n_windows, len(GRID)) heart-band power on the HR grid, each row summing to 1."""
    n = int(round(win_s * fs))
    out = np.zeros((len(starts), len(GRID)))
    for k, t0 in enumerate(starts):
        i0 = int(round(t0 * fs))
        f, p = spectrum(heart[i0:i0 + n], fs)
        m = (f >= HEART_BAND[0] - 0.05) & (f <= HEART_BAND[1] + 0.05)
        out[k] = np.interp(GRID / 60.0, f[m], p[m])
    out /= out.sum(1, keepdims=True) + 1e-30
    return out


def _log_emission(spec: np.ndarray, gamma: float) -> np.ndarray:
    # gamma > 1 sharpens the spectrum so that clear peaks dominate weak ones
    return gamma * np.log(spec + 1e-12)


def _log_transition(step_bpm: float) -> np.ndarray:
    d = GRID[:, None] - GRID[None, :]
    lt = -0.5 * (d / step_bpm) ** 2
    return lt - np.logaddexp.reduce(lt, axis=1, keepdims=True)


def viterbi(spec: np.ndarray, step_bpm: float = 3.0, gamma: float = 2.0) -> np.ndarray:
    le = _log_emission(spec, gamma)
    lt = _log_transition(step_bpm)
    n, m = le.shape
    score = le[0].copy()
    back = np.zeros((n, m), np.int32)
    for t in range(1, n):
        cand = score[:, None] + lt          # from i to j
        back[t] = cand.argmax(0)
        score = cand.max(0) + le[t]
    path = np.empty(n, np.int32)
    path[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return GRID[path]


def forward(spec: np.ndarray, step_bpm: float = 3.0, gamma: float = 2.0) -> np.ndarray:
    le = _log_emission(spec, gamma)
    lt = _log_transition(step_bpm)
    out = np.empty(len(spec))
    alpha = le[0] - np.logaddexp.reduce(le[0])
    out[0] = GRID[alpha.argmax()]
    for t in range(1, len(spec)):
        pred = np.logaddexp.reduce(alpha[:, None] + lt, axis=0)
        alpha = pred + le[t]
        alpha -= np.logaddexp.reduce(alpha)
        out[t] = GRID[alpha.argmax()]
    return out
