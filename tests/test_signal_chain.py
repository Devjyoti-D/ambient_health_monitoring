"""Tests for filtering, heart-rate estimation, reference HR and quality scoring."""

import numpy as np
import pandas as pd
import pytest

from ahm.bp import bp_upstrokes
from ahm.demod import WAVELENGTH, demodulate
from ahm.ecg import ecg_hr_windows, window_starts
from ahm.filters import decimate_to, heartbeat, respiration
from ahm.ptt import bp_artifact_mask
from ahm.radar_hr import peak_hr, radar_hr_windows, spectral_hr
from ahm.sqi import rejection_curve, rule_sqi

FS = 100.0


def chest(t, f_resp=0.25, f_heart=1.2, a_resp=3e-3, a_heart=0.15e-3):
    return a_resp * np.sin(2 * np.pi * f_resp * t) + a_heart * np.sin(2 * np.pi * f_heart * t)


def test_decimate_keeps_low_frequency_content():
    fs_in = 2000.0
    t = np.arange(0, 20, 1 / fs_in)
    x = np.sin(2 * np.pi * 1.0 * t)
    y = decimate_to(x, fs_in, FS)
    assert len(y) == len(x) // 20
    t_out = np.arange(len(y)) / FS
    core = slice(200, -200)  # ignore filter edge effects
    ref = np.sin(2 * np.pi * t_out[core])
    # Chebyshev anti-alias ripple (0.05 dB), doubled by zero-phase filtering over two
    # stages, scales amplitude by up to ~2.5%; phase/frequency are untouched.
    gain = np.dot(y[core], ref) / np.dot(ref, ref)
    assert gain == pytest.approx(1.0, abs=0.03)
    assert np.allclose(y[core], gain * ref, atol=1e-3)


def test_decimate_rejects_non_integer_factor():
    with pytest.raises(ValueError):
        decimate_to(np.zeros(100), 2000.0, 300.0)


def test_bands_separate_breathing_and_heartbeat():
    t = np.arange(0, 60, 1 / FS)
    x = chest(t)
    h, r = heartbeat(x, FS), respiration(x, FS)
    core = slice(500, -500)
    assert np.std(h[core]) == pytest.approx(0.15e-3 / np.sqrt(2), rel=0.1)
    assert np.std(r[core]) == pytest.approx(3e-3 / np.sqrt(2), rel=0.1)


@pytest.mark.parametrize("bpm", [55, 72, 96, 140])
def test_spectral_hr_recovers_known_rate(bpm):
    t = np.arange(0, 10, 1 / FS)
    x = np.sin(2 * np.pi * bpm / 60 * t)
    assert spectral_hr(x, FS) == pytest.approx(bpm, abs=0.5)


def test_peak_hr_counts_pulses():
    t = np.arange(0, 10, 1 / FS)
    assert peak_hr(np.sin(2 * np.pi * 1.25 * t), FS) == pytest.approx(75, abs=1.5)


def test_end_to_end_radar_hr_from_synthetic_iq():
    """I/Q with imbalance -> displacement -> heart band -> HR per window."""
    fs_radar = 2000.0
    t = np.arange(0, 40, 1 / fs_radar)
    x = chest(t, f_heart=1.1)  # 66 bpm
    phi = 4 * np.pi * x / WAVELENGTH
    rng = np.random.default_rng(1)
    i = 1.2 * np.cos(phi) + 0.3 + rng.normal(0, 0.002, t.size)
    q = 0.9 * np.sin(phi + 0.2) - 0.1 + rng.normal(0, 0.002, t.size)
    disp, _ = demodulate(i, q)
    d100 = decimate_to(disp, fs_radar, FS)
    starts = window_starts(40, 10, 5)
    hr = radar_hr_windows(heartbeat(d100, FS), FS, starts, 10)
    assert np.all(np.abs(hr - 66) < 1.0)


def test_ecg_window_hr_and_cv():
    r = np.arange(0, 60, 0.8)  # 75 bpm, perfectly regular
    starts = window_starts(60, 10, 2)
    hr, cv = ecg_hr_windows(r, starts, 10, return_cv=True)
    assert np.allclose(hr[np.isfinite(hr)], 75)
    assert np.nanmax(cv) < 1e-9


def test_ecg_window_hr_flags_alternating_detection():
    # R and T detected alternately: intervals 0.3 / 0.5 s -> high CV
    r = np.cumsum(np.tile([0.3, 0.5], 60))
    _, cv = ecg_hr_windows(r, window_starts(r[-1], 10, 2), 10, rr_range=(0.25, 2.0), return_cv=True)
    assert np.nanmin(cv) > 0.2


def _bp_wave(t, bpm=70):
    ph = (t * bpm / 60) % 1.0
    return 80 + 40 * np.exp(-((ph - 0.15) / 0.06) ** 2) + 10 * np.exp(-((ph - 0.45) / 0.05) ** 2)  # with dicrotic wave


def test_bp_upstrokes_ignore_dicrotic_wave():
    t = np.arange(0, 30, 1 / FS)
    up = bp_upstrokes(_bp_wave(t), FS)
    assert 60 * len(up) / 30 == pytest.approx(70, abs=3)


def test_bp_artifact_mask_flags_flat_and_clipped_segments():
    t = np.arange(0, 60, 1 / FS)
    bp = _bp_wave(t)
    bp[2000:3000] = 192.0          # clipped
    bp[4000:4500] = bp[4000]       # flat
    m = bp_artifact_mask(bp)
    assert m[2100:2900].all() and m[4100:4400].all()
    assert not m[500:1500].any()


def test_rejection_curve_monotone_for_informative_score():
    rng = np.random.default_rng(0)
    err = np.abs(rng.normal(0, 5, 2000))
    curve = rejection_curve(-err, err)  # a perfect score: lowest error first
    assert curve["mae"].is_monotonic_increasing
    assert curve["kept"].iloc[-1] == pytest.approx(1.0)


def test_rule_sqi_orients_components():
    df = pd.DataFrame({"peak_fraction": [0.9, 0.1], "second_peak_ratio": [0.1, 0.9],
                       "jump_score": [2.0, 50.0], "temporal_dev": [0.5, 20.0]})
    s = rule_sqi(df)
    assert s.iloc[0] > s.iloc[1]
