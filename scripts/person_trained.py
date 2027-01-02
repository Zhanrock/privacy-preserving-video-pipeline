"""
person_trained.py -- attackers that learn from covered footage of OTHER people (run 2027-01-01-c, mock review 2027-01-01c)
==========================================================================================================================
The people of a portal are split into two halves. An attacker for one half learns only from the other half's crops, covered in the same way, from both portals:
  linear  the frozen network's features, whitened with the regularised within-person scatter of the training people (what differs between two looks at one person counts less)
  tuned   OSNet-AIN itself, all layers, cross-entropy over the training people, then the same whitening
Test tracks are compared with the tracks of ALL people, as for the frozen networks, so the rates can be compared.
"""
from __future__ import annotations

import time

import numpy as np

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def halves(people, seed=0):
    u = np.array(sorted(set(people)))
    np.random.default_rng(seed).shuffle(u)
    return [set(u[::2]), set(u[1::2])]


def whitener(X, y, lam=0.1):
    """Map x -> L^T (x - mean) with L L^T = (S_w + lam * tr(S_w)/d * I)^-1."""
    X, mu = np.asarray(X, np.float64), np.mean(X, 0)
    R = np.concatenate([X[y == c] - X[y == c].mean(0) for c in np.unique(y)])
    S = R.T @ R / len(R)
    S += lam * np.trace(S) / len(S) * np.eye(len(S)) + 1e-12 * np.eye(len(S))
    w, V = np.linalg.eigh(S)
    P = V / np.sqrt(np.maximum(w, 1e-12))
    return lambda Z: (np.asarray(Z, np.float64) - mu) @ P


def batch(ims, rng=None):
    import cv2

    x = np.stack([cv2.resize(c, (128, 256), interpolation=cv2.INTER_AREA if c.shape[0] > 256 else cv2.INTER_LINEAR) for c in ims])
    x = ((x[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)
    if rng is not None:                                          # shift by up to 8 px and mirror half of them
        for i in range(len(x)):
            dy, dx = rng.integers(-8, 9, 2)
            x[i] = np.roll(x[i], (dy, dx), (1, 2))
            if rng.random() < 0.5:
                x[i] = x[i][:, :, ::-1]
    return np.ascontiguousarray(x)


def tune(net, ims, y, epochs=12, lr=3e-4, bs=32, seed=0, log=print):
    """Fine-tune a copy of a torchreid network; returns an embedding function."""
    import copy

    import torch

    net = copy.deepcopy(net)
    for p in net.parameters():
        p.requires_grad_(True)
    torch.manual_seed(seed)
    rng, cls = np.random.default_rng(seed), np.unique(y)
    t, d = np.searchsorted(cls, y), net.classifier.in_features
    net.classifier = torch.nn.Linear(d, len(cls))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * max(1, len(ims) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(epochs):
        net.train()
        t0, loss_sum, hit, order = time.time(), 0.0, 0, rng.permutation(len(ims))
        for i in range(0, len(order) - bs + 1, bs):
            j = order[i:i + bs]
            out = net(torch.from_numpy(batch([ims[k] for k in j], rng)))
            loss = torch.nn.functional.cross_entropy(out, torch.from_numpy(t[j]), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum, hit = loss_sum + loss.item() * len(j), hit + int((out.argmax(1).numpy() == t[j]).sum())
        log(f"    epoch {ep + 1}/{epochs} loss {loss_sum / len(order):.3f} training hits {hit / len(order):.2f} [{time.time() - t0:.0f}s]")
    net.eval()

    def f(ims, b=32):
        with torch.no_grad():
            v = np.concatenate([net(torch.from_numpy(batch(ims[i:i + b]))).numpy() for i in range(0, len(ims), b)]).astype(np.float64)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-10)

    return f


def track_means(Z, track):
    M = np.zeros((track.max() + 1, Z.shape[1]))
    np.add.at(M, track, Z)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-10)
