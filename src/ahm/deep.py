"""Deep time-series models for radar windows, trained leave-one-subject-out.

Architectures (all 1-D, input: 3 channels x 1000 samples = 10 s at 100 Hz):

* ``resnet``       ResNet-1D (residual blocks, Wang et al. 2017 style baseline for time series)
* ``inception``    InceptionTime-style blocks with multi-scale kernels (Fawaz et al. 2020)
* ``transformer``  convolutional stem -> Transformer encoder over ~62 tokens
* ``hybrid``       ResNet-1D branch fused with an MLP on the hand-crafted quality features
* ``simple``       plain 5-block CNN (the first quality model), as a baseline

Tasks:

* ``quality``  binary: is the spectral radar HR within 5 bpm of the ECG?
* ``hr``       heart rate as a distribution over 40-180 bpm (1 bpm bins), trained with
               Gaussian soft labels (sigma 2 bpm). The prediction is the expected value
               around the arg-max, and the peak probability is a built-in confidence.

Channels, each z-scored within the window: heartbeat band (0.8-3 Hz), wide band
(0.4-3.5 Hz, which keeps sub-band energy for slow hearts) and displacement (0.1-3 Hz).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .filters import bandpass, heartbeat
from .pipeline import FS, cache_dir, load_cached

SEED = 42
HR_BINS = np.arange(40.0, 181.0, 1.0)


def window_tensor3(df: pd.DataFrame, win_s: float = 10.0) -> np.ndarray:
    n = int(win_s * FS)
    X = np.zeros((len(df), 3, n), np.float32)
    for (subj, scen), idx in df.groupby(["subject", "scenario"]).groups.items():
        disp = load_cached(next(cache_dir().glob(f"{subj}_*_{scen}.npz")))["disp"].astype(float)
        chans = (heartbeat(disp, FS), bandpass(disp, FS, (0.4, 3.5), order=3), bandpass(disp, FS, (0.1, 3.0), order=2))
        pos = df.index.get_indexer(idx)
        for p, t0 in zip(pos, df.loc[idx, "t_start"].to_numpy()):
            i0 = int(round(t0 * FS))
            for c, sig in enumerate(chans):
                s = sig[i0:i0 + n]
                X[p, c] = (s - s.mean()) / (s.std() + 1e-12)
    return X


# ----------------------------------------------------------------------------- networks

def build(arch: str, n_out: int, n_feat: int = 0):
    import torch
    import torch.nn as nn

    class ResBlock(nn.Module):
        def __init__(self, cin, cout, k, stride):
            super().__init__()
            self.c1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False)
            self.b1 = nn.BatchNorm1d(cout)
            self.c2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False)
            self.b2 = nn.BatchNorm1d(cout)
            self.sk = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                       if (cin != cout or stride != 1) else nn.Identity())

        def forward(self, x):
            return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.sk(x))

    def resnet_trunk():
        return nn.Sequential(
            nn.Conv1d(3, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
            ResBlock(32, 32, 9, 1), ResBlock(32, 64, 9, 2), ResBlock(64, 64, 7, 1),
            ResBlock(64, 128, 7, 2), ResBlock(128, 128, 5, 1), ResBlock(128, 128, 5, 2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())

    class Inception(nn.Module):
        def __init__(self, cin, nf=32):
            super().__init__()
            self.bott = nn.Conv1d(cin, nf, 1, bias=False) if cin > 1 else nn.Identity()
            cb = nf if cin > 1 else cin
            self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding=k // 2, bias=False) for k in (39, 19, 9)])
            self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, nf, 1, bias=False))
            self.bn = nn.BatchNorm1d(4 * nf)

        def forward(self, x):
            b = self.bott(x)
            return torch.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))

    class InceptionNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv1d(3, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.ReLU())  # 500 samples
            self.blocks = nn.ModuleList([Inception(32 if i == 0 else 128) for i in range(6)])
            self.short = nn.ModuleList([nn.Sequential(nn.Conv1d(32, 128, 1, bias=False), nn.BatchNorm1d(128)),
                                        nn.Sequential(nn.Conv1d(128, 128, 1, bias=False), nn.BatchNorm1d(128))])
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten())

        def forward(self, x):
            x = self.stem(x)
            res = x
            for i, b in enumerate(self.blocks):
                x = b(x)
                if i % 3 == 2:
                    x = torch.relu(x + self.short[i // 3](res))
                    res = x
            return self.head(x)

    class ConvTransformer(nn.Module):
        def __init__(self, d=96):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(3, 48, 9, 2, 4), nn.BatchNorm1d(48), nn.GELU(),
                nn.Conv1d(48, d, 9, 2, 4), nn.BatchNorm1d(d), nn.GELU(),
                nn.Conv1d(d, d, 7, 2, 3), nn.BatchNorm1d(d), nn.GELU(),
                nn.Conv1d(d, d, 5, 2, 2), nn.BatchNorm1d(d), nn.GELU())  # 1000 -> 63 tokens
            self.pos = nn.Parameter(torch.zeros(1, 63, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)

        def forward(self, x):
            h = self.stem(x).transpose(1, 2)
            h = self.enc(h + self.pos[:, :h.shape[1]])
            return self.norm(h.mean(1))

    class Head(nn.Module):
        def __init__(self, trunk, dim):
            super().__init__()
            self.trunk = trunk
            self.feat = (nn.Sequential(nn.Linear(n_feat, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
                         if n_feat else None)
            self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim + (64 if n_feat else 0), n_out))

        def forward(self, x, f=None):
            h = self.trunk(x)
            if self.feat is not None:
                h = torch.cat([h, self.feat(f)], 1)
            return self.out(h)

    if arch == "simple":  # the plain 5-block CNN used for the first quality model
        def blk(cin, cout, k):
            return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(), nn.MaxPool1d(2))
        trunk = nn.Sequential(blk(3, 16, 9), blk(16, 32, 9), blk(32, 64, 7), blk(64, 64, 5), blk(64, 64, 5),
                              nn.AdaptiveAvgPool1d(1), nn.Flatten())
        return Head(trunk, 64)
    if arch in ("resnet", "hybrid"):
        return Head(resnet_trunk(), 128)
    if arch == "inception":
        return Head(InceptionNet(), 128)
    if arch == "transformer":
        return Head(ConvTransformer(), 96)
    raise ValueError(arch)


# ----------------------------------------------------------------------------- training

def _soft_labels(hr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    t = np.exp(-0.5 * ((HR_BINS[None, :] - hr[:, None]) / sigma) ** 2)
    return (t / t.sum(1, keepdims=True)).astype(np.float32)


def decode_hr(prob: np.ndarray, half: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Local expected value around the arg-max (robust to bimodal outputs) and peak probability."""
    k = prob.argmax(1)
    hr = np.empty(len(prob))
    for i, j in enumerate(k):
        lo, hi = max(0, j - half), min(prob.shape[1], j + half + 1)
        w = prob[i, lo:hi]
        hr[i] = (HR_BINS[lo:hi] * w).sum() / w.sum()
    return hr, prob.max(1)


def _fit_predict(Xg, Yg, Fg, tr, te, task: str, arch: str, epochs: int, batch: int, lr: float,
                 weight_decay: float) -> np.ndarray:
    """Train one network on rows ``tr`` and return predictions for rows ``te`` (torch index tensors)."""
    import torch
    import torch.nn as nn

    dev = Xg.device.type
    n_out = 1 if task == "quality" else len(HR_BINS)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    F = None
    if Fg is not None:  # standardise features with training-fold statistics only
        mu, sd = Fg[tr].mean(0), Fg[tr].std(0) + 1e-6
        F = (Fg - mu) / sd
    net = build(arch, n_out, 0 if Fg is None else Fg.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(tr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    if task == "quality":
        pw = (1 - Yg[tr].mean()) / Yg[tr].mean()
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    for _ in range(epochs):
        net.train()
        perm = tr[torch.from_numpy(rng.permutation(len(tr))).to(dev)]
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb = Xg[b] * (-1.0 if rng.random() < 0.5 else 1.0)  # demodulation sign is arbitrary
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = net(xb, F[b] if F is not None else None)
            if task == "quality":
                loss = lossf(z.float().squeeze(1), Yg[b])
            else:
                loss = -(Yg[b] * torch.log_softmax(z.float(), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    net.eval()
    with torch.no_grad():
        preds = []
        for sign in (1.0, -1.0):  # sign-flip test-time augmentation
            zs = []
            for i in range(0, len(te), 1024):
                b = te[i:i + 1024]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    zs.append(net(sign * Xg[b], F[b] if F is not None else None).float())
            z = torch.cat(zs)
            preds.append(torch.sigmoid(z).squeeze(1) if task == "quality" else torch.softmax(z, 1))
        return (0.5 * (preds[0] + preds[1])).cpu().numpy()


def _to_device(X, y, task, feats):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    Xg = torch.from_numpy(X).to(dev)
    Yg = torch.from_numpy(y.astype(np.float32) if task == "quality" else _soft_labels(y)).to(dev)
    Fg = torch.from_numpy(feats.astype(np.float32)).to(dev) if feats is not None else None
    return Xg, Yg, Fg


def _fold_file(ckpt_dir: Path | None, subject) -> Path | None:
    if ckpt_dir is None:
        return None
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / f"{subject}.npy"


def loso_train(X: np.ndarray, groups: np.ndarray, task: str, arch: str, y: np.ndarray,
               feats: np.ndarray | None = None, epochs: int = 15, batch: int = 256, lr: float = 2e-3,
               weight_decay: float = 1e-2, verbose: bool = True, ckpt_dir: Path | None = None) -> np.ndarray:
    """Returns out-of-subject P(good) for task 'quality', or (n, n_bins) probabilities for 'hr'.

    With ``ckpt_dir`` each finished fold is saved there and reused on a re-run, so an
    interrupted job resumes where it stopped. Every fold re-seeds itself, so resumed
    results are identical to an uninterrupted run.
    """
    import torch

    Xg, Yg, Fg = _to_device(X, y, task, feats)
    out = np.full((len(X),) if task == "quality" else (len(X), len(HR_BINS)), np.nan, np.float32)
    subjects = np.unique(groups)
    t_start = time.time()
    for k, s in enumerate(subjects):
        tr = torch.from_numpy(np.flatnonzero(groups != s)).to(Xg.device)
        te = torch.from_numpy(np.flatnonzero(groups == s)).to(Xg.device)
        f = _fold_file(ckpt_dir, s)
        if f is not None and f.exists():
            out[te.cpu().numpy()] = np.load(f)
            continue
        out[te.cpu().numpy()] = _fit_predict(Xg, Yg, Fg, tr, te, task, arch, epochs, batch, lr, weight_decay)
        if f is not None:
            np.save(f, out[te.cpu().numpy()])
        if verbose:
            el = time.time() - t_start
            print(f"  [{arch}/{task}] fold {k + 1:2d}/{len(subjects)} {s}  "
                  f"elapsed {el / 60:.1f} min, eta {el / (k + 1) * (len(subjects) - k - 1) / 60:.1f} min", flush=True)
    return out


def loso_train_nested(X: np.ndarray, groups: np.ndarray, y: np.ndarray, arch: str, configs: list[dict],
                      n_inner: int = 5, batch: int = 256, verbose: bool = True,
                      ckpt_dir: Path | None = None) -> tuple[np.ndarray, list[dict]]:
    """Deep HR with hyper-parameters chosen inside each outer fold.

    For every held-out subject, ``n_inner`` of the remaining subjects (chosen at
    random with a fixed seed) form an inner validation set. Each config is trained
    on the other training subjects and scored by MAE on the inner set; the best is
    retrained on all training subjects and predicts the held-out subject.
    """
    import torch

    Xg, Yg, _ = _to_device(X, y, "hr", None)
    dev = Xg.device
    out = np.full((len(X), len(HR_BINS)), np.nan, np.float32)
    subjects = np.unique(groups)
    log = []
    t_start = time.time()
    for k, s in enumerate(subjects):
        others = subjects[subjects != s]
        inner = np.random.default_rng(SEED + k).choice(others, n_inner, replace=False)
        f = _fold_file(ckpt_dir, s)
        if f is not None and f.exists():
            out[groups == s] = np.load(f)
            log.append(json.loads(f.with_suffix(".json").read_text()))
            continue
        fit_idx = torch.from_numpy(np.flatnonzero((groups != s) & ~np.isin(groups, inner))).to(dev)
        val_idx = torch.from_numpy(np.flatnonzero(np.isin(groups, inner))).to(dev)
        maes = []
        for cfg in configs:
            p = _fit_predict(Xg, Yg, None, fit_idx, val_idx, "hr", arch, cfg["epochs"], batch, cfg["lr"], cfg["weight_decay"])
            hr, _ = decode_hr(p)
            maes.append(float(np.mean(np.abs(hr - y[val_idx.cpu().numpy()]))))
        best = configs[int(np.argmin(maes))]
        tr = torch.from_numpy(np.flatnonzero(groups != s)).to(dev)
        te = torch.from_numpy(np.flatnonzero(groups == s)).to(dev)
        out[te.cpu().numpy()] = _fit_predict(Xg, Yg, None, tr, te, "hr", arch, best["epochs"], batch, best["lr"], best["weight_decay"])
        log.append({"subject": str(s), "inner_subjects": " ".join(inner), **{f"inner_mae_{i}": m for i, m in enumerate(maes)},
                    "chosen": int(np.argmin(maes))})
        if f is not None:
            np.save(f, out[te.cpu().numpy()])
            f.with_suffix(".json").write_text(json.dumps(log[-1]))
        if verbose:
            el = time.time() - t_start
            print(f"  [nested {arch}] fold {k + 1:2d}/{len(subjects)} {s} inner MAE {np.round(maes, 2)} -> cfg {np.argmin(maes)}  "
                  f"eta {el / (k + 1) * (len(subjects) - k - 1) / 60:.0f} min", flush=True)
    return out, log
