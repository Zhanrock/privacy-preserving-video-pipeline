"""
eval_finetuned_attacker.py -- a stronger attacker: FaceNet fine-tuned on anonymized faces
=========================================================================================
Called by experiments/run_one.sh (method "finetuned_attacker", run 2026-12-25-b). No LLM calls.

The strongest attacker so far is a linear (LDA) head on frozen recognizer embeddings, trained on anonymized
and clear photos of other people. This tests an attacker that adapts the network itself, as in
McPherson et al. (2016) and Hao et al. (2019). ArcFace buffalo_l ships as ONNX and cannot be trained here,
so this fine-tunes the PyTorch FaceNet (Inception-ResNet-v1, VGGFace2 weights):

  people     every LFW person with >= 2 photos and a face found in both, first two photos, the same
             two folds as eval_scaled.py (rng 0), so the numbers line up with runs 21-b and 23-a.
  training   for fold k, the network from repeat_2 upwards (--unfreeze; the stem stays frozen and its
             output is cached once) plus a CosFace head over the training people is trained on their
             anonymized AND clear photos (both photos, random horizontal flip), fixed epochs and rates.
  test       the people of the other fold, whom the network has not seen. Probe: anonymized photo p.
             Gallery photo g = 1 - p, three ways:
               ft_clear    fine-tuned embedding of the clear gallery photo
               ft_matched  fine-tuned embedding of the gallery photo anonymized like the probe
               ft_both     normalized mean of the two (registered primary, as lda_both)
             plus, on the same people, the frozen-FaceNet LDA head of eval_scaled.py ("trained") for the lift.
One setting per job: repeat r scores --settings[r]. Hits are stored per person as in eval_scaled.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SETTINGS = ("clear", "gaussian_r70_p15", "pixelate_r7_p8", "gaussian_r50_p8", "pixelate_r10_p0", "pixelate_r12_p0")
STEM = ("conv2d_1a", "conv2d_2a", "conv2d_2b", "maxpool_3a", "conv2d_3b", "conv2d_4a", "conv2d_4b", "repeat_1",
        "mixed_6a", "repeat_2", "mixed_7a", "repeat_3", "block8")


def parse_key(key: str):
    """'pixelate_r7_p8' -> AnonSpec('pixelate', 7, 'relative', 8); 'clear' and 'solid' as such."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    if key in ("clear", "solid"):
        return AnonSpec(key)
    if key in ("dp2face", "dp2face_q25"):      # DeepPrivacy2's face generator (run 2026-12-31-a); q25: box grown by 25 % of the face width (2026-12-31-e)
        from extra_anonymizers import ExtraSpec

        return ExtraSpec("dp2face", 25 if key.endswith("q25") else 0, "relative", 0)
    if key in ("dp2body", "personmask", "personbox"):      # the whole person (run 2027-01-01-b)
        from extra_anonymizers import ExtraSpec

        return ExtraSpec(key, 0, "relative", 0)
    m = re.fullmatch(r"(solid|avgface)_p(\d+)", key)
    if m:
        from extra_anonymizers import ExtraSpec

        return AnonSpec("solid", 0, "absolute", int(m[2])) if m[1] == "solid" else ExtraSpec("avgface", 0, padding=int(m[2]))
    m = re.fullmatch(r"(avghead|blackbox|bgonly|flatbox)_q(\d+)", key)
    if m:
        from extra_anonymizers import ExtraSpec

        return ExtraSpec(m[1], float(m[2]), "relative", 0)
    m = re.fullmatch(r"(gaussian|pixelate)_([ar])([0-9.]+)_p(\d+)", key)
    if not m:
        raise ValueError(f"bad setting key {key}")
    return AnonSpec(m[1], float(m[3]), {"r": "relative", "a": "absolute"}[m[2]], int(m[4]))


class Split:
    """InceptionResnetV1 cut before module `first_trained`: frozen(x) runs the stem, top(z) the rest to a unit embedding."""

    def __init__(self, net, first_trained: str = "repeat_2"):
        import torch

        self.torch, self.net = torch, net
        i = STEM.index(first_trained)
        self.frozen_names, self.top_names = STEM[:i], STEM[i:]
        for n in self.frozen_names:
            for p in getattr(net, n).parameters():
                p.requires_grad_(False)

    def frozen(self, x):
        with self.torch.no_grad():
            for n in self.frozen_names:
                getattr(self.net, n).eval()
                x = getattr(self.net, n)(x)
        return x

    def top(self, z):
        F = self.torch.nn.functional
        for n in self.top_names:
            z = getattr(self.net, n)(z)
        z = self.net.avgpool_1a(z)
        z = self.net.last_bn(self.net.last_linear(z.view(z.shape[0], -1)))
        return F.normalize(z, dim=1)

    def trainable(self):
        mods = [getattr(self.net, n) for n in self.top_names] + [self.net.last_linear, self.net.last_bn]
        return [p for m in mods for p in m.parameters()]

    def share(self) -> float:
        tr = sum(p.numel() for p in self.trainable())
        return tr / sum(p.numel() for p in self.net.parameters() )


def cosface_loss(torch, emb, W, y, s=30.0, m=0.2):
    logits = emb @ torch.nn.functional.normalize(W, dim=1).T
    logits = logits - m * torch.nn.functional.one_hot(y, W.shape[0]).to(logits.dtype)
    return torch.nn.functional.cross_entropy(s * logits, y)


def _train_mode(split, on: bool):
    """Training mode for the trained part only (the frozen stem stays in eval mode)."""
    if hasattr(split, "set_train"):                                    # ArcSplit (eval_finetuned_arcface.py)
        split.set_train(on)
        return
    for n in split.top_names + ("last_linear", "last_bn"):
        getattr(split.net, n).train(on)


def finetune(split, feats, labels, epochs=10, batch=64, lr=1e-4, lr_head=1e-2, seed=0, time_left=None, log=print):
    """feats: (N, 2 flips, C, H, W) float16 stem outputs; labels 0..K-1. Trains split.top in place.
    Stops early (and says so) if the projected time would pass `time_left` seconds."""
    torch = split.torch
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    K = int(labels.max()) + 1
    W = torch.nn.Parameter(torch.randn(K, 512) * 0.01)
    opt = torch.optim.Adam([{"params": split.trainable(), "lr": lr}, {"params": [W], "lr": lr_head}])
    y_all = torch.from_numpy(labels.astype(np.int64))
    done, t0, losses = 0, time.time(), []
    for ep in range(epochs):
        _train_mode(split, True)
        idx, tot = g.permutation(len(labels)), 0.0
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            if len(b) < 2:
                continue
            flip = g.integers(0, 2, len(b))
            z = torch.from_numpy(feats[b, flip].astype(np.float32))
            loss = cosface_loss(torch, split.top(z), W, y_all[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        done = ep + 1
        losses.append(tot / len(idx))
        per = (time.time() - t0) / done
        log(f"  epoch {done}/{epochs} loss {losses[-1]:.3f} [{per:.0f}s/epoch]")
        if time_left is not None and per * (done + 1) > time_left and done < epochs:
            log(f"  time: stopping after {done} epochs")
            break
    _train_mode(split, False)
    return {"epochs_run": done, "epochs_planned": epochs, "loss": losses}


def embed_top(split, feats, batch=128):
    torch = split.torch
    with torch.no_grad():
        return np.concatenate([split.top(torch.from_numpy(feats[i:i + batch].astype(np.float32))).numpy()
                               for i in range(0, len(feats), batch)]).astype(np.float64)


def stem_feats(split, crops, batch=64, pre=None):
    """(N, 2, C, H, W) float16: stem outputs of each crop and of its mirror image. pre: crop -> CHW float32
    (default FaceNet's)."""
    import recognizers as rec

    pre = pre or rec.pre_facenet
    torch = split.torch
    out = []
    for i in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack([pre(c) for c in crops[i:i + batch]]))
        out.append(np.stack([split.frozen(x).numpy(), split.frozen(torch.flip(x, dims=[3])).numpy()], 1).astype(np.float16))
    return np.concatenate(out)


def _unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def ft_hits(ea, ec, people, test):
    """ea, ec: (2 photos, people, 512) fine-tuned embeddings of anonymized and clear photos.
    Returns {name: (2, n_test) bool} for probe = photo 1-g against gallery photo g, test people only."""
    from eval_scaled import hits

    ids = people[test]
    out = {k: np.zeros((2, test.sum()), bool) for k in ("ft_clear", "ft_matched", "ft_both")}
    for g in (0, 1):
        p = ea[1 - g][test]
        gc, ga = ec[g][test], ea[g][test]
        out["ft_clear"][g] = hits(p @ gc.T, ids, ids)
        out["ft_matched"][g] = hits(p @ ga.T, ids, ids)
        out["ft_both"][g] = hits(p @ _unit(gc + ga).T, ids, ids)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--part", type=int, required=True, help="index into --settings")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--unfreeze", default="repeat_2", choices=STEM)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-people", type=int, default=None, help="smoke tests only")
    ap.add_argument("--max-minutes", type=float, default=165)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.part >= len(args.settings):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"method": "finetuned_attacker", "part": args.part, "complete": True, "results": []}))
        return

    import torch

    import recognizers as rec
    from eval_scaled import pack, score
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator, _iou

    torch.set_num_threads(max(1, torch.get_num_threads()))

    class Faces(ReIDEvaluator):
        def evaluate(self, spec):
            return {"attack_acc": float("nan")}

        def _embed(self, crops, batch=32):
            self.clear_crops = crops
            return np.zeros((len(crops), 1))

    folder = Path(tempfile.mkdtemp()) / "all"
    n = build_train_gallery(args.lfw, folder, set(), min_photos=2, cap=2)
    faces = Faces(folder, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                  scale=args.reid_scale, max_identities=args.max_people, oracle=False)
    people = np.array([u for u in faces.uniq if (faces.ids == u).sum() == 2])
    order = np.array([np.where(faces.ids == u)[0] for u in people]).T      # (2, people)
    folds = np.random.default_rng(0).permutation(len(people)) % 2          # as eval_scaled.py
    print(f"{n} people, {len(people)} with a face found in both photos, {time.time() - t0:.0f}s", flush=True)

    spec = parse_key(args.settings[args.part])
    crops, found = [], np.zeros(len(faces.items), bool)
    for i, (_, frame, box, _) in enumerate(faces.items):
        a = faces.anonymize(frame, box, spec)
        d = faces._detect(a)
        found[i] = d is not None and _iou(d[0], box) >= 0.5
        crops.append(faces._align(a, d[1]) if d is not None else faces._crop(a, box))
    clear_crops = faces.clear_crops
    print(f"{spec.key}: anonymized, utility {found[order].mean():.3f} [{time.time() - t0:.0f}s]", flush=True)

    # baseline on the same people: frozen FaceNet + the LDA head of eval_scaled.py
    frozen = rec.load("facenet")
    base = score(frozen(crops)[order], frozen(clear_crops)[order], people, folds)
    print(f"  frozen FaceNet: " + " ".join(f"{k}={v['acc']:.3f}" for k, v in base.items()), flush=True)

    split = Split(rec.load_facenet(), args.unfreeze)
    share = split.share()
    fa = stem_feats(split, [crops[j] for j in order.ravel()])                  # photo-major: (2 * people, 2 flips, C, H, W)
    fa = fa.reshape(2, len(people), *fa.shape[1:])
    fc = stem_feats(split, [clear_crops[j] for j in order.ravel()]).reshape(fa.shape)
    print(f"  stem features {fa.shape} float16, trainable share {share:.2f} [{time.time() - t0:.0f}s]", flush=True)
    init_state = {k: v.clone() for k, v in split.net.state_dict().items()}

    out = {k: np.zeros((2, len(people)), bool) for k in ("ft_clear", "ft_matched", "ft_both")}
    train_info = []
    for k in (0, 1):
        split.net.load_state_dict(init_state)
        test, train = folds == k, folds != k
        idx = np.where(train)[0]
        lab = np.arange(len(idx))                                           # 0..K-1
        X = np.concatenate([fa[0, idx], fa[1, idx], fc[0, idx], fc[1, idx]])
        y = np.tile(lab, 4)
        left = args.max_minutes * 60 - (time.time() - t0)
        budget = left * (0.45 if k == 0 else 0.9)                          # keep time for fold 1 and scoring
        print(f"fold {k}: training on {len(idx)} people, {len(y)} photos", flush=True)
        info = finetune(split, X, y, epochs=args.epochs, time_left=budget, log=lambda s: print(s, flush=True))
        ea = np.stack([embed_top(split, fa[g, :, 0]) for g in (0, 1)])
        ec = np.stack([embed_top(split, fc[g, :, 0]) for g in (0, 1)])
        for name, h in ft_hits(ea, ec, people, test).items():
            out[name][:, test] = h
        train_info.append(info)
        print(f"  fold {k}: " + " ".join(f"{nm}={out[nm][:, test].mean():.3f}" for nm in out) + f" [{time.time() - t0:.0f}s]", flush=True)

    res = {"method": "finetuned_attacker", "reid_scale": args.reid_scale, "part": args.part, "setting": spec.key,
           "spec": asdict(spec), "n_people": len(people), "n_people_found": n, "median_face_px": faces.face_px,
           "folds": folds.tolist(), "unfreeze": args.unfreeze, "trainable_share": share, "train": train_info,
           "utility": float(found[order].mean()), "found": [pack(found[order[0]]), pack(found[order[1]])],
           "frozen_facenet": base,
           "finetuned": {k: {"acc": float(v.mean()), "hits": [pack(v[0]), pack(v[1])]} for k, v in out.items()},
           "complete": all(t["epochs_run"] == t["epochs_planned"] for t in train_info),
           "minutes": (time.time() - t0) / 60}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, default=str))
    print(f"{spec.key}: " + " ".join(f"{k}={v['acc']:.3f}" for k, v in res["finetuned"].items())
          + f" (frozen LDA {base['trained']['acc']:.3f}) [{res['minutes']:.0f} min]\nsaved {args.out}")


if __name__ == "__main__":
    main()
