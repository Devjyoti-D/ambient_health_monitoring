"""Tests for HR tracking, deep-HR decoding and label-free gating."""

import numpy as np
import pandas as pd
import pytest

from ahm.deep import HR_BINS, _soft_labels, build, decode_hr
from ahm.hr_report import label_free_accept
from ahm.tracking import GRID, forward, viterbi


def _spectra(hr_path, outliers=()):
    spec = np.exp(-0.5 * ((GRID[None, :] - np.asarray(hr_path)[:, None]) / 1.5) ** 2) + 1e-3
    for i, f in outliers:  # a stronger spurious peak in some windows
        spec[i] += 3 * np.exp(-0.5 * ((GRID - f) / 1.5) ** 2)
    return spec / spec.sum(1, keepdims=True)


def test_viterbi_ignores_isolated_spurious_peaks():
    true = np.linspace(65, 75, 60)
    spec = _spectra(true, outliers=[(10, 130), (30, 50), (31, 50)])
    naive = GRID[spec.argmax(1)]
    tracked = viterbi(spec)
    assert np.abs(naive - true).max() > 40
    assert np.abs(tracked - true).max() < 1.5


def test_forward_is_causal():
    true = np.full(40, 70.0)
    spec = _spectra(true)
    a = forward(spec)
    spec2 = spec.copy()
    spec2[30:] = _spectra(np.full(10, 120.0))  # change the future only
    b = forward(spec2)
    assert np.array_equal(a[:30], b[:30])


def test_soft_labels_and_decoding_round_trip():
    hr = np.array([47.3, 72.0, 133.6])
    est, conf = decode_hr(_soft_labels(hr, sigma=2.0))
    assert np.allclose(est, hr, atol=0.3)
    assert np.all((conf > 0) & (conf < 1))


def test_decoding_picks_main_mode_of_bimodal_output():
    p = np.exp(-0.5 * ((HR_BINS - 60) / 2) ** 2) + 0.6 * np.exp(-0.5 * ((HR_BINS - 120) / 2) ** 2)
    est, _ = decode_hr((p / p.sum())[None, :])
    assert est[0] == pytest.approx(60, abs=0.5)  # not the mean (~82)


@pytest.mark.parametrize("arch", ["simple", "resnet", "inception", "transformer"])
def test_architectures_output_shape(arch):
    torch = pytest.importorskip("torch")
    net = build(arch, len(HR_BINS)).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 1000))
    assert tuple(out.shape) == (2, len(HR_BINS))


def test_label_free_threshold_uses_other_subjects_only():
    v = pd.DataFrame({"subject": ["A"] * 5 + ["B"] * 5,
                      "conf": [0.9, 0.8, 0.7, 0.6, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1]})
    acc = label_free_accept(v, "conf", reject=0.2)
    # B's threshold comes from A (high) -> all of B rejected; A's from B (0.1) -> all of A kept
    assert acc[:5].all() and not acc[5:].any()


def test_loso_checkpoint_resume_matches_uninterrupted_run(tmp_path):
    pytest.importorskip("torch")
    from ahm.deep import loso_train

    rng = np.random.default_rng(0)
    X = rng.standard_normal((90, 3, 1000)).astype(np.float32)
    groups = np.repeat(np.array(["A", "B", "C"]), 30)
    y = rng.uniform(55, 100, 90)
    kw = dict(task="hr", arch="simple", y=y, epochs=1, batch=32, verbose=False)
    full = loso_train(X, groups, **kw)
    ck = tmp_path / "folds"
    loso_train(X, groups, ckpt_dir=ck, **kw)
    (ck / "B.npy").unlink()  # simulate an interrupted job: one fold missing
    resumed = loso_train(X, groups, ckpt_dir=ck, **kw)
    np.testing.assert_array_equal(full, resumed)
