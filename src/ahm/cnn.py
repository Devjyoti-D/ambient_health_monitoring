"""A small 1-D CNN that scores window quality from the radar signal itself.

Input per window (10 s at 100 Hz) has two channels, each z-scored within the
window: the heartbeat-band signal and the band-limited (0.1-3 Hz) chest
displacement. The model learns which waveforms give a trustworthy spectral HR
estimate. It is trained leave-one-subject-out on the GPU, like the
feature-based models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .filters import bandpass, heartbeat
from .pipeline import FS, cache_dir, load_cached

SEED = 42


def window_tensor(df: pd.DataFrame, win_s: float = 10.0) -> np.ndarray:
    """(n_windows, 2, 1000) float32 array aligned with the rows of ``df``."""
    n = int(win_s * FS)
    X = np.zeros((len(df), 2, n), np.float32)
    for (subj, scen), idx in df.groupby(["subject", "scenario"]).groups.items():
        f = next(cache_dir().glob(f"{subj}_*_{scen}.npz"))
        disp = load_cached(f)["disp"].astype(float)
        h = heartbeat(disp, FS)
        b = bandpass(disp, FS, (0.1, 3.0), order=2)
        pos = df.index.get_indexer(idx)
        for p, t0 in zip(pos, df.loc[idx, "t_start"].to_numpy()):
            i0 = int(round(t0 * FS))
            for c, sig in enumerate((h, b)):
                s = sig[i0:i0 + n]
                X[p, c] = (s - s.mean()) / (s.std() + 1e-12)
    return X


def _net():
    import torch.nn as nn

    def block(cin, cout, k):
        return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(),
                             nn.MaxPool1d(2))

    return nn.Sequential(
        block(2, 16, 9), block(16, 32, 9), block(32, 64, 7), block(64, 64, 5), block(64, 64, 5),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1),
    )


def loso_cnn(X: np.ndarray, y: np.ndarray, groups: np.ndarray, epochs: int = 12,
             batch: int = 256, lr: float = 2e-3, verbose: bool = True) -> np.ndarray:
    import torch
    import torch.nn as nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True  # reproducible convolutions
    torch.backends.cudnn.benchmark = False
    out = np.full(len(y), np.nan)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.float32))
    for k, s in enumerate(np.unique(groups)):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        tr = np.flatnonzero(groups != s)
        te = np.flatnonzero(groups == s)
        net = _net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(tr) / batch)))
        pos_w = torch.tensor((1 - y[tr].mean()) / y[tr].mean(), device=dev)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        rng = np.random.default_rng(SEED)
        Xtr_gpu, ytr_gpu = Xt[tr].to(dev), yt[tr].to(dev)
        for _ in range(epochs):
            net.train()
            perm = torch.from_numpy(rng.permutation(len(tr))).to(dev)
            for i in range(0, len(tr), batch):
                b = perm[i:i + batch]
                xb = Xtr_gpu[b]
                if rng.random() < 0.5:  # demodulation sign is arbitrary
                    xb = -xb
                opt.zero_grad()
                loss = lossf(net(xb).squeeze(1), ytr_gpu[b])
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.no_grad():
            xte = Xt[te].to(dev)
            p = 0.5 * (torch.sigmoid(net(xte)) + torch.sigmoid(net(-xte))).squeeze(1)
        out[te] = p.cpu().numpy()
        if verbose:
            print(f"  fold {k + 1:2d}/{len(np.unique(groups))} ({s}) done", flush=True)
    return out
