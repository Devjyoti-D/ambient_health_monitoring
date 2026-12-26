"""Loading recordings from the Schellenberger et al. (2020) radar dataset.

Each subject has a folder (``GDN0001`` ... ``GDN0030``) holding one ``.mat`` file
per scenario, e.g. ``GDN0001_1_Resting.mat``. Variables of interest:

=================  =========================================================
``radar_i/q``      in-phase / quadrature radar baseband (mV), ``fs_radar``
``tfm_ecg1/2``     ECG leads from the Task Force Monitor (mV), ``fs_ecg``
``tfm_bp``         continuous blood pressure (mmHg), ``fs_bp``
``tfm_icg``        impedance cardiogram, ``tfm_z0`` base impedance
``tfm_intervention``  event markers (e.g. Valsalva start/stop, tilt)
=================  =========================================================

Sampling rates are taken from the file when present. Signals are returned as
1-D float64 arrays, which avoids the (N, 1) column shape MATLAB saves.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCENARIOS = ("Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown")


def data_root() -> Path:
    """Folder that contains the extracted subject folders."""
    base = Path(os.environ.get("AHM_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
    return base / "raw" if (base / "raw").exists() else base


def _load_mat(path: Path) -> dict:
    """Read a .mat file with scipy, falling back to h5py for v7.3 files."""
    try:
        from scipy.io import loadmat

        raw = loadmat(path, squeeze_me=True, struct_as_record=False)
        return {k: v for k, v in raw.items() if not k.startswith("__")}
    except NotImplementedError:  # MATLAB v7.3 = HDF5
        import h5py

        out = {}
        with h5py.File(path, "r") as f:
            for k, v in f.items():
                if isinstance(v, h5py.Dataset):
                    out[k] = np.squeeze(v[()])
        return out


def _vec(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).ravel()


def _scalar(d: dict, *names: str, default: float | None = None) -> float | None:
    for n in names:
        if n in d:
            return float(np.asarray(d[n]).ravel()[0])
    return default


@dataclass
class Recording:
    subject: str
    scenario: str
    path: Path
    fs_radar: float
    radar_i: np.ndarray
    radar_q: np.ndarray
    fs_ecg: float
    ecg1: np.ndarray
    ecg2: np.ndarray
    fs_bp: float
    bp: np.ndarray
    fs_icg: float | None = None
    icg: np.ndarray | None = None
    intervention: np.ndarray | None = None
    fs_intervention: float | None = None
    extra: dict = field(default_factory=dict, repr=False)

    @property
    def duration_s(self) -> float:
        return len(self.radar_i) / self.fs_radar

    def t_radar(self) -> np.ndarray:
        return np.arange(len(self.radar_i)) / self.fs_radar

    def t_ecg(self) -> np.ndarray:
        return np.arange(len(self.ecg1)) / self.fs_ecg

    def t_bp(self) -> np.ndarray:
        return np.arange(len(self.bp)) / self.fs_bp


def _infer_fs(n: int, n_radar: int, fs_radar: float) -> float:
    """Sampling rate of a reference signal assuming it spans the radar duration."""
    return n / (n_radar / fs_radar)


def load_recording(path: str | Path) -> Recording:
    path = Path(path)
    d = _load_mat(path)
    m = re.match(r"(GDN\d{4})_\d+_(\w+)\.mat", path.name)
    subject, scenario = (m.group(1), m.group(2)) if m else (path.parent.name, path.stem)

    fs_radar = _scalar(d, "fs_radar", default=2000.0)
    ri, rq = _vec(d["radar_i"]), _vec(d["radar_q"])
    ecg1 = _vec(d["tfm_ecg1"])
    ecg2 = _vec(d["tfm_ecg2"]) if "tfm_ecg2" in d else np.full_like(ecg1, np.nan)
    bp = _vec(d["tfm_bp"])

    # Prefer stored sampling rates; otherwise infer them from the array lengths
    fs_ecg = _scalar(d, "fs_ecg") or _infer_fs(len(ecg1), len(ri), fs_radar)
    fs_bp = _scalar(d, "fs_bp") or _infer_fs(len(bp), len(ri), fs_radar)

    icg = _vec(d["tfm_icg"]) if "tfm_icg" in d else None
    fs_icg = (_scalar(d, "fs_icg") or _infer_fs(len(icg), len(ri), fs_radar)) if icg is not None else None
    interv = _vec(d["tfm_intervention"]) if "tfm_intervention" in d else None
    fs_int = (_scalar(d, "fs_intervention") or _infer_fs(len(interv), len(ri), fs_radar)) if interv is not None and interv.size > 1 else None

    known = {"radar_i", "radar_q", "fs_radar", "tfm_ecg1", "tfm_ecg2", "tfm_bp", "tfm_icg",
             "tfm_intervention", "fs_ecg", "fs_bp", "fs_icg", "fs_intervention"}
    extra = {k: v for k, v in d.items() if k not in known}

    return Recording(subject, scenario, path, fs_radar, ri, rq, fs_ecg, ecg1, ecg2, fs_bp, bp,
                     fs_icg, icg, interv, fs_int, extra)


def find_recordings(root: str | Path | None = None, scenario: str | None = None) -> list[Path]:
    root = Path(root) if root else data_root()
    files = sorted(root.rglob("GDN*_*.mat"))
    if scenario:
        files = [f for f in files if f.stem.endswith("_" + scenario)]
    return files
