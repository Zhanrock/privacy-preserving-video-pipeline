"""
eval_restorer.py -- an attacker that restores the face before recognizing it (mock review 2026-12-29b, S2)
=========================================================================================================
Called by experiments/run_one.sh (method "restorer", run 2026-12-29-d). No LLM calls, no third-party restoration weights.

  people     tested: every LFW person with >= 2 photos and a face found in both, first two photos, folds as eval_scaled.py.
             trained on: the LFW people with exactly one photo, none of whom is ever a probe or a gallery entry.
  network    a small U-Net (three levels, residual output) on the attacker's own aligned 112 x 112 crops. Input: the
             anonymized crop. Target: the same crop of the clear FULL-RESOLUTION photo under the same transform, so at
             29 px faces it also learns to upsample. L1 loss, Adam 1e-3 with cosine decay, batch 16, flips, EPOCHS epochs.
  attack     restored probes against clear gallery photos (raw_clear_half) and with the linear head of eval_scaled.py on
             restored crops (trained), frozen ArcFace; next to the same numbers without restoration.
One setting per job: repeat r scores --settings[r] (default SETTINGS; run 2026-12-29-e gives its own list). Hits are stored per person as in eval_scaled.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_finetuned_attacker import parse_key  # noqa: E402

SETTINGS = ("gaussian_r70_p15", "gaussian_r50_p8", "pixelate_r7_p8", "pixelate_r6_p8", "gaussian_r85_p0")
EPOCHS = 15
SIZE = 112


def make_net(width: int = 16):
    import torch
    import torch.nn as nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                             nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            self.e1, self.e2, self.e3, self.mid = block(3, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w)
            self.d3, self.d2, self.d1 = block(12 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w)
            self.out = nn.Conv2d(w, 3, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            F = nn.functional
            up = lambda z: F.interpolate(z, scale_factor=2, mode="nearest")   # noqa: E731
            a = self.e1(x)
            b = self.e2(F.max_pool2d(a, 2))
            c = self.e3(F.max_pool2d(b, 2))
            m = self.mid(F.max_pool2d(c, 2))
            z = self.d3(torch.cat([up(m), c], 1))
            z = self.d2(torch.cat([up(z), b], 1))
            return x + self.out(self.d1(torch.cat([up(z), a], 1)))

    return UNet()


def to_x(crops):
    return (np.stack(crops).astype(np.float32) / 255.0).transpose(0, 3, 1, 2)


def train(X, Y, epochs=EPOCHS, batch=16, seed=0, budget=None, log=print):
    """X, Y: uint8 (N, 112, 112, 3) anonymized and clear crops. Returns (net, info)."""
    import torch

    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    steps = epochs * (len(X) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1), 1e-5)
    t0, losses = time.time(), []
    for ep in range(epochs):
        idx, tot, n = g.permutation(len(X)), 0.0, 0
        for i in range(0, len(idx) - batch + 1, batch):
            b = idx[i:i + batch]
            x, y = torch.from_numpy(to_x(X[b])), torch.from_numpy(to_x(Y[b]))
            if g.random() < 0.5:
                x, y = x.flip(3), y.flip(3)
            loss = (net(x) - y).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        losses.append(tot / max(n, 1))
        per = (time.time() - t0) / (ep + 1)
        log(f"  epoch {ep + 1}/{epochs} L1 {losses[-1]:.4f} [{per:.0f}s/epoch]")
        if budget and per * (ep + 2) > budget and ep + 1 < epochs:
            log("  time: stopping early")
            break
    net.eval()
    return net, {"epochs_run": len(losses), "epochs_planned": epochs, "l1": losses}


def restore(net, crops, batch=64):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            y = net(torch.from_numpy(to_x(crops[i:i + batch]))).clamp(0, 1).numpy()
            out += list(np.round(y.transpose(0, 2, 3, 1) * 255).astype(np.uint8))
    return out


def pair(tools, full, scale, spec, iou):
    """(anonymized crop, clear full-resolution crop under the same transform, clear aligned gallery crop, found) or None."""
    from privacy_pipeline.attacks.reid_eval import ARCFACE_TEMPLATE

    frame = full if scale == 1.0 else cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dc, d = tools._detect(full), tools._detect(frame)
    if dc is None or d is None:
        return None
    box = d[0]
    a = tools.anonymize(frame, box, spec)
    da = tools._detect(a)
    if da is not None:
        crop = tools._align(a, da[1])
        M, _ = cv2.estimateAffinePartial2D(da[1] / scale, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        target = cv2.warpAffine(full, M, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=0.0)
    else:
        crop = tools._crop(a, box)
        target = tools._crop(full, tuple(int(round(v / scale)) for v in box))
    return crop, target, tools._align(full, dc[1]), da is not None and iou(da[0], box) >= 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    import recognizers as rec
    from eval_scaled import pack, score
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator, _iou

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "",
                                                  (320, 320), score_threshold=0.45, nms_threshold=0.3)

    T, spec = Tools(), parse_key(args.settings[args.part])
    root = Path(tempfile.mkdtemp())
    build_train_gallery(args.lfw, root / "test", set(), min_photos=2, cap=2)
    tested = {p.name for p in (root / "test").iterdir()}
    build_train_gallery(args.lfw, root / "train", tested, min_photos=1, cap=1)
    assert not tested & {p.name for p in (root / "train").iterdir()}

    def load(folder):
        for p in sorted(folder.iterdir()):
            yield p.name, [pair(T, cv2.imread(str(f)), args.reid_scale, spec, _iou) for f in sorted(p.glob("*.jpg"))]

    P = [v[0] for _, v in load(root / "train") if v[0]]
    X, Y = np.stack([p[0] for p in P]), np.stack([p[1] for p in P])
    del P
    names, A, C, F = [], [], [], []
    for name, v in load(root / "test"):
        if len(v) == 2 and all(v):
            names.append(name)
            A.append([p[0] for p in v]); C.append([p[2] for p in v]); F.append([p[3] for p in v])   # noqa: E702
    n = len(names)
    people, folds = np.array(names), np.random.default_rng(0).permutation(n) % 2
    flat = lambda Z: [z[g] for g in (0, 1) for z in Z]   # noqa: E731  photo-major
    print(f"{len(X)} training photos of untested people, {n} tested people [{time.time() - t0:.0f}s]", flush=True)

    e = rec.load("arcface")
    emb = lambda crops: e(crops).reshape(2, n, -1)       # noqa: E731
    clear, anon = emb(flat(C)), emb(flat(A))
    base = score(anon, clear, people, folds)
    net, info = train(X, Y, args.epochs, budget=args.max_minutes * 60 - (time.time() - t0), log=lambda s: print(s, flush=True))
    rest = score(emb(restore(net, flat(A))), clear, people, folds)
    F = np.array(F)
    res = {"method": "restorer", "reid_scale": args.reid_scale, "part": args.part, "setting": spec.key, "spec": asdict(spec),
           "n_people": n, "n_train_photos": len(X), "folds": folds.tolist(), "utility": float(F.mean()),
           "found": [pack(F[:, 0]), pack(F[:, 1])], "unrestored": base, "restored": rest, "train": info,
           "complete": info["epochs_run"] == info["epochs_planned"], "minutes": (time.time() - t0) / 60}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, default=str))
    f = lambda s: " ".join(f"{k}={v['acc']:.3f}" for k, v in s.items())   # noqa: E731
    print(f"{spec.key}: unrestored {f(base)} | restored {f(rest)} [{res['minutes']:.0f} min]")


if __name__ == "__main__":
    main()
