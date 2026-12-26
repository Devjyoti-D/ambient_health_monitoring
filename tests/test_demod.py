import numpy as np
import pytest

from ahm.demod import WAVELENGTH, correct_iq, demodulate, fit_ellipse, phase_to_displacement


def _iq(x, gain_i=1.0, gain_q=1.0, phase_err=0.0, dc=(0.0, 0.0), phi0=0.3):
    phi = 4 * np.pi * x / WAVELENGTH + phi0
    return gain_i * np.cos(phi) + dc[0], gain_q * np.sin(phi + phase_err) + dc[1]


def _align(est, true):
    """Demodulation is defined up to sign and offset."""
    true = true - true.mean()
    return est * np.sign(np.dot(est, true)), true


def test_wavelength_24ghz():
    assert WAVELENGTH == pytest.approx(12.49e-3, rel=1e-3)


def test_half_wavelength_motion_is_one_full_phase_turn():
    # Moving lambda/2 changes the round trip by lambda -> 2*pi phase
    phase = np.array([0.0, 2 * np.pi])
    d = phase_to_displacement(phase)
    assert d[1] - d[0] == pytest.approx(WAVELENGTH / 2)


def test_sine_displacement_ideal_receiver():
    fs = 1000
    t = np.arange(0, 20, 1 / fs)
    x = 1e-3 * np.sin(2 * np.pi * 0.3 * t)  # 1 mm breathing-like motion
    i, q = _iq(x)
    est, _ = demodulate(i, q)
    est, true = _align(est, x)
    assert np.max(np.abs(est - true)) < 1e-9
    assert np.ptp(est) == pytest.approx(2e-3, rel=1e-6)


def test_sine_displacement_with_iq_imbalance():
    fs = 1000
    t = np.arange(0, 30, 1 / fs)
    x = 4e-3 * np.sin(2 * np.pi * 0.25 * t) + 0.2e-3 * np.sin(2 * np.pi * 1.2 * t)
    i, q = _iq(x, gain_i=1.3, gain_q=0.8, phase_err=0.25, dc=(0.4, -0.3))
    est, ell = demodulate(i, q)
    est, true = _align(est, x)
    assert ell.xc == pytest.approx(0.4, abs=1e-6)
    assert ell.yc == pytest.approx(-0.3, abs=1e-6)
    assert np.sqrt(np.mean((est - true) ** 2)) < 1e-9


def test_correction_maps_ellipse_to_unit_circle():
    phi = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    i = 2.0 * np.cos(phi) + 1.0
    q = 0.5 * np.sin(phi + 0.4) - 2.0
    ic, qc, _ = correct_iq(i, q, fit_ellipse(i, q))
    assert np.allclose(np.hypot(ic, qc), 1.0, atol=1e-8)


def test_noisy_short_arc_still_close():
    rng = np.random.default_rng(0)
    fs = 500
    t = np.arange(0, 60, 1 / fs)
    x = 2.5e-3 * np.sin(2 * np.pi * 0.2 * t)  # ~ 290 degree arc
    i, q = _iq(x, gain_i=1.1, gain_q=0.9, phase_err=0.1, dc=(0.2, 0.1))
    i += rng.normal(0, 0.01, i.size)
    q += rng.normal(0, 0.01, q.size)
    est, _ = demodulate(i, q)
    est, true = _align(est, x)
    assert np.sqrt(np.mean((est - true) ** 2)) < 0.05e-3  # < 50 micrometres
