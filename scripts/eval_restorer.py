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
A job name may carry options after the setting key (run 2026-12-29-f): "@j75" compresses every anonymized frame, training and
test, at that JPEG quality; "@s1" changes the training seed; "@fold" trains one network per fold on the other fold's people
(the people the linear head sees) instead of the one-photo people. "head_more" is the linear head on UNRESTORED crops fitted
with the one-photo people added, so that method and amount of training data can be told apart. "fallback" is the share of
test crops for which the detector found no face and the crop was cut with the clear frame's box.
Run 2026-12-30-a: "@h23" passes every anonymized frame, training and test, through H.264 at that constant rate factor, as the last
frame of a 12-frame clip that pans by one pixel per frame (h264 below). "@fant" replaces the U-Net by our own reimplementation of the
published Fantomas autoencoder (Todt et al., PoPETs 2024, Section 5 and Appendix B), see make_fantomas and train_fantomas.
Run 2026-12-30-b: "@box" gives the attacker a better crop where the detector finds no face: aligned as usual, on the landmarks of an
average face in that box, instead of the box itself resized to a square. The aligned crop shows a rim around the box.
One setting per job: repeat r scores --settings[r] (default SETTINGS; run 2026-12-29-e gives its own list). Hits are stored per person as in eval_scaled.py.
"""

from __future__ import annotations

import argparse
import json
import pickle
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


def make_fantomas(c1: int = 32, c2: int = 8, size: int = SIZE):
    """Published design: two convolutions, each with LeakyReLU and max pooling, one linear layer over the whole code, two transposed
    convolutions with LeakyReLU, one convolution back to three channels. The paper's channel counts are not in its text; ours keep the
    linear layer (6,272 x 6,272) trainable on a CPU, and the input is the 112 px crop of our other attackers instead of 224 px."""
    import torch.nn as nn

    s = size // 4
    n = c2 * s * s
    return nn.Sequential(nn.Conv2d(3, c1, 3, padding=1), nn.LeakyReLU(), nn.MaxPool2d(2), nn.Conv2d(c1, c2, 3, padding=1), nn.LeakyReLU(),
                         nn.MaxPool2d(2), nn.Flatten(), nn.Linear(n, n), nn.Unflatten(1, (c2, s, s)), nn.ConvTranspose2d(c2, c1, 2, stride=2),
                         nn.LeakyReLU(), nn.ConvTranspose2d(c1, c1, 2, stride=2), nn.LeakyReLU(), nn.Conv2d(c1, 3, 3, padding=1))


def ssim(x, y, win=11, sigma=1.5):
    """Mean structural similarity of two (N, 3, H, W) batches in [0, 1], Gaussian window."""
    import torch
    import torch.nn.functional as F

    g = torch.exp(-(torch.arange(win) - win // 2).float() ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    f = lambda z: F.conv2d(F.conv2d(z, g.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3), g.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)   # noqa: E731
    mx, my = f(x), f(y)
    vx, vy, c = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * c + 9e-4)) / ((mx * mx + my * my + 1e-4) * (vx + vy + 9e-4))).mean()


def train_fantomas(X, Y, epochs=200, batch=64, seed=0, budget=None, log=print):
    """Published schedule: SSIM loss, learning rate 1e-4, batch 64, rate x 0.75 after 5 epochs without a better validation loss, at most 200
    epochs, stop after 20 without improvement; the best weights are kept. Ours: Adam and a 10 % validation split."""
    import copy

    import torch

    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net, idx = make_fantomas(), g.permutation(len(X))
    va, tr = idx[:max(len(X) // 10, 1)], idx[max(len(X) // 10, 1):]
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.75, patience=5)
    t0, best, keep, since, val, done = time.time(), np.inf, None, 0, [], False
    for ep in range(epochs):
        p = g.permutation(tr)
        for i in range(0, max(len(p) - batch, 0) + 1, batch):
            b = p[i:i + batch]
            loss = 1 - ssim(net(torch.from_numpy(to_x(X[b]))), torch.from_numpy(to_x(Y[b])))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(np.mean([1 - ssim(net(torch.from_numpy(to_x(X[va[i:i + batch]]))), torch.from_numpy(to_x(Y[va[i:i + batch]]))).item()
                               for i in range(0, len(va), batch)]))
        sched.step(v)
        val.append(v)
        if v < best:
            best, keep, since = v, copy.deepcopy(net.state_dict()), 0
        else:
            since += 1
        per = (time.time() - t0) / (ep + 1)
        if ep % 5 == 0:
            log(f"  epoch {ep + 1} validation 1-SSIM {v:.4f} best {best:.4f} [{per:.0f}s/epoch]")
        if since >= 20 or ep + 1 == epochs:
            done = True
            break
        if budget and per * (ep + 2) > budget:
            log("  time: stopping early")
            break
    net.load_state_dict(keep)
    net.eval()
    n = len(val)
    return net, {"epochs_run": n, "epochs_planned": n if done else epochs, "validation": val, "best": best}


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


def parse_job(name):
    """"gaussian_r70_p15@j75@s1" -> (spec, {"jpeg": 75, "seed": 1, "fold": False})."""
    import extra_anonymizers as xa

    key, *opts = name.split("@")
    o = {"jpeg": 0, "seed": 0, "fold": False, "h264": 0, "fant": False, "box": False}
    for x in opts:
        if x in ("fold", "fant", "box"):
            o[x] = True
        elif x[0] in "jsh" and x[1:].isdigit():
            o[{"j": "jpeg", "s": "seed", "h": "h264"}[x[0]]] = int(x[1:])
        else:
            raise ValueError(name)
    extra = {"deface": xa.ExtraSpec("deface_blur", mask_scale=1.3, ellipse=True), "dppix": xa.ExtraSpec("dppix", 16, "absolute", 8, 16, 0.5)}
    return extra.get(key) or parse_key(key), o


def compress(im, quality):
    if not quality:
        return im
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def h264(im, crf, n=12):
    """The last frame of an n-frame H.264 clip (libx264, preset medium, 4:2:0) in which the scene pans by one pixel per frame and
    ends on `im`; borders are replicated."""
    if not crf:
        return im
    import io

    import av

    H, W = im.shape[:2]
    big = cv2.copyMakeBorder(im, 0, H % 2, n, n + W % 2, cv2.BORDER_REPLICATE)
    h, w, buf = H + H % 2, W + W % 2, io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=25, options={"crf": str(crf), "preset": "medium"})
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for i in range(n):
            o = i + 1
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(big[:, o:o + w]), format="bgr24")))
        c.mux(s.encode())
    buf.seek(0)
    with av.open(buf) as c:
        out = [f.to_ndarray(format="bgr24") for f in c.decode(video=0)]
    assert len(out) == n
    return np.ascontiguousarray(out[-1][:H, :W])


def pair(tools, full, scale, spec, iou, jpeg=0, crf=0, on_box=False):
    """(anonymized crop, clear full-resolution crop under the same transform, clear aligned gallery crop, found) or None."""
    from privacy_pipeline.attacks.reid_eval import ARCFACE_TEMPLATE

    frame = full if scale == 1.0 else cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dc, d = tools._detect(full), tools._detect(frame)
    if dc is None or d is None:
        return None
    box = d[0]
    a = h264(compress(tools.anonymize(frame, box, spec), jpeg), crf)
    da = tools._detect(a)
    seen = {d: any(iou((q.x, q.y, q.w, q.h), box) >= 0.5 for q in o.detect(a)) for d, o in getattr(tools, "others", {}).items()}
    if da is not None:
        crop = tools._align(a, da[1])
        M, _ = cv2.estimateAffinePartial2D(da[1] / scale, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        target = cv2.warpAffine(full, M, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=0.0)
    elif on_box:
        from extra_anonymizers import box_landmarks

        lm = box_landmarks(box)
        M, _ = cv2.estimateAffinePartial2D(lm / scale, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        crop, target = tools._align(a, lm), cv2.warpAffine(full, M, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=0.0)
    else:
        crop = tools._crop(a, box)
        target = tools._crop(full, tuple(int(round(v / scale)) for v in box))
    return crop, target, tools._align(full, dc[1]), da is not None and iou(da[0], box) >= 0.5, da is None, seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--detectors", action="store_true", help="also re-detection by RetinaFace and Haar on the test frames (2026-12-30-h)")
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--shards", type=Path, help="folder with the anonymized crops prepared by --shard")
    ap.add_argument("--shard", type=int, nargs=2, metavar=("K", "N"), help="only prepare every N-th person from K on, into --shards")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    import extra_anonymizers as xa
    import recognizers as rec
    from eval_scaled import HEAD, hits, pack, score, unpack
    from eval_trained_attacker import build_train_gallery, fit
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator, _iou

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "",
                                                  (320, 320), score_threshold=0.45, nms_threshold=0.3)

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T, (spec, opt) = Tools(), parse_job(args.settings[args.part])
    root = Path(tempfile.mkdtemp())
    build_train_gallery(args.lfw, root / "test", set(), min_photos=2, cap=2)
    tested = {p.name for p in (root / "test").iterdir()}
    build_train_gallery(args.lfw, root / "train", tested, min_photos=1, cap=1)
    assert not tested & {p.name for p in (root / "train").iterdir()}

    def one(p):
        return p.name, [pair(T, cv2.imread(str(f)), args.reid_scale, spec, _iou, opt["jpeg"], opt["h264"], opt["box"]) for f in sorted(p.glob("*.jpg"))]

    def load(folder):
        folders = sorted(folder.iterdir())
        if not args.shards:
            yield from (one(p) for p in folders)
            return
        got = {}                                                 # slow anonymizers (DeepPrivacy2) are run beforehand by separate programs (run 2026-12-31-f)
        for f in sorted(args.shards.glob(f"{folder.name}_*.pkl")):
            got.update(pickle.loads(f.read_bytes()))             # written by this script in the same job
        assert set(got) == {p.name for p in folders}, f"{len(got)} of {len(folders)} people prepared"
        yield from ((p.name, got.pop(p.name)) for p in folders)

    if args.shard is not None:
        k, m = args.shard
        cv2.setNumThreads(1)
        args.shards.mkdir(parents=True, exist_ok=True)
        for part in ("train", "test"):
            if part == "test" and args.detectors:
                from privacy_pipeline.anonymizer.detectors import create_face_detector
                T.others = {d: create_face_detector(d, padding=0) for d in ("retinaface", "haar_cascade")}
            todo, done = sorted((root / part).iterdir())[k::m], {}
            for i, p in enumerate(todo):
                done.update([one(p)])
                if i % 100 == 0:
                    print(f"shard {k}: {part} {i}/{len(todo)} [{time.time() - t0:.0f}s]", flush=True)
            (args.shards / f"{part}_{k}.pkl").write_bytes(pickle.dumps(done))
        return

    P = [v[0] for _, v in load(root / "train") if v[0]]
    X, Y, XC = np.stack([p[0] for p in P]), np.stack([p[1] for p in P]), [p[2] for p in P]
    del P
    if args.detectors:
        from privacy_pipeline.anonymizer.detectors import create_face_detector
        T.others = {d: create_face_detector(d, padding=0) for d in ("retinaface", "haar_cascade")}
    names, A, B, C, F, L, O = [], [], [], [], [], [], []
    for name, v in load(root / "test"):
        if len(v) == 2 and all(v):
            names.append(name)
            A.append([p[0] for p in v]); B.append([p[1] for p in v]); C.append([p[2] for p in v])   # noqa: E702
            F.append([p[3] for p in v]); L.append([p[4] for p in v]); O.append([p[5] for p in v])   # noqa: E702
    n = len(names)
    people, folds = np.array(names), np.random.default_rng(0).permutation(n) % 2
    flat = lambda Z: [z[g] for g in (0, 1) for z in Z]   # noqa: E731  photo-major
    print(f"{len(X)} training photos of untested people, {n} tested people [{time.time() - t0:.0f}s]", flush=True)

    e = rec.load("arcface")
    emb = lambda crops: e(crops).reshape(2, n, -1)       # noqa: E731
    clear, anon = emb(flat(C)), emb(flat(A))
    base = score(anon, clear, people, folds)
    # the linear head on unrestored crops with the one-photo people added to its training set
    xa_e, xc_e, more = e(list(X)), e(XC), np.zeros((2, n), bool)
    extra_ids = np.array([f"extra{i}" for i in range(len(X))])
    for k in (0, 1):
        test, tr = folds == k, folds != k
        head = fit(*HEAD, np.concatenate([*anon[:, tr], xa_e]), np.concatenate([*clear[:, tr], xc_e]),
                   np.concatenate([people[tr], people[tr], extra_ids]))
        for g in (0, 1):
            more[g, test] = hits(head(anon[1 - g][test], clear[g][test], anon[g][test]), people[test], people[test])
    print(f"head_more {more.mean():.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)      # kept if the time limit cuts the training; "partial", so no analysis reads it as a result of the restorer
    args.out.write_text(json.dumps({"method": "restorer_partial", "job": args.settings[args.part], "reid_scale": args.reid_scale, "n_people": n, "folds": folds.tolist(), "utility": float(np.mean(F)), "unrestored": base}, default=str))
    say = lambda s: print(s, flush=True)                 # noqa: E731
    left = args.max_minutes * 60 - (time.time() - t0)
    if not opt["fold"]:
        net, info = train_fantomas(X, Y, seed=opt["seed"], budget=left, log=say) if opt["fant"] else train(X, Y, args.epochs, seed=opt["seed"], budget=left, log=say)
        rest = score(emb(restore(net, flat(A))), clear, people, folds)
    else:
        H, infos, fa, fb = {}, [], np.stack(flat(A)), np.stack(flat(B))
        for k in (0, 1):
            tr2 = np.tile(folds != k, 2)
            # twice as many photos per person but fewer people: keep the number of steps of the default attacker
            net, inf = train(fa[tr2], fb[tr2], round(args.epochs * len(X) / tr2.sum()), seed=opt["seed"], budget=left * 0.45, log=say)
            infos.append(inf)
            for a, v in score(emb(restore(net, flat(A))), clear, people, folds).items():
                h = np.array([unpack(s, n) for s in v["hits"]])
                H.setdefault(a, np.zeros((2, n), bool))[:, folds == k] = h[:, folds == k]
        rest = {a: {"acc": float(h.mean()), "hits": [pack(h[0]), pack(h[1])]} for a, h in H.items()}
        info = {"epochs_run": min(i["epochs_run"] for i in infos), "epochs_planned": infos[0]["epochs_planned"], "folds": infos}
        info["epochs_run"] = info["epochs_planned"] if all(i["epochs_run"] == i["epochs_planned"] for i in infos) else info["epochs_run"]
    F = np.array(F)
    res = {"method": "restorer", "reid_scale": args.reid_scale, "part": args.part, "setting": spec.key, "job": args.settings[args.part], **opt, "spec": asdict(spec), "fallback": float(np.mean(L)), "other_detectors": {d: float(np.mean([p[d] for v in O for p in v])) for d in O[0][0]},
           "head_more": {"acc": float(more.mean()), "hits": [pack(more[0]), pack(more[1])]},
           "n_people": n, "n_train_photos": len(X), "folds": folds.tolist(), "utility": float(F.mean()),
           "found": [pack(F[:, 0]), pack(F[:, 1])], "unrestored": base, "restored": rest, "train": info,
           "complete": info["epochs_run"] == info["epochs_planned"], "minutes": (time.time() - t0) / 60}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, default=str))
    f = lambda s: " ".join(f"{k}={v['acc']:.3f}" for k, v in s.items())   # noqa: E731
    print(f"{spec.key}: unrestored {f(base)} | restored {f(rest)} [{res['minutes']:.0f} min]")


if __name__ == "__main__":
    main()
