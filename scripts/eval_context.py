"""
eval_context.py -- what do the pixels AROUND an opaque face mask still say? (mock review 2026-12-30c, M1)
=========================================================================================================
Called by experiments/run_one.sh (method "r30c"). No LLM calls.

Our face recognizers see a 112 x 112 crop aligned on the face. An average-head mask with a 25 % margin fills nearly all of it, so their
failure says little. This gives attackers wider views of the same LFW photos as eval_scaled.py: squares of 2 and 3 face widths around
the box and the whole photo. "real" is the share of pixels in each view that the mask does not cover.
  networks   ArcFace on the 112 px view; ResNet-50 (torchvision, ImageNet weights, 2,048 pooled features) on the 224 px view, a general
             image descriptor that sees hair, clothes and background
  attackers  plain (clear gallery view), matched (gallery view masked like the probe) and trained (linear head of eval_scaled.py fitted on
             the other half of the people), all in galleries of half the people
  controls   blackbox_q60 (hair gone too), bgonly_q60 (the column with head and body gone: background only). LFW often holds two photos of
             a person from one event, so background alone can link them.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

VIEWS = (2, 3, 0)


def load_resnet():
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity()
    net.eval()
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def f(crops, batch=32):
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), batch):
                x = np.stack([((c[..., ::-1].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1) for c in crops[i:i + batch]])
                out.append(net(torch.from_numpy(x)).numpy())
        v = np.concatenate(out).astype(np.float64)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-10)

    return f


def half(anon, clear, people, folds):
    """{attacker: accuracy and hits} in galleries of one fold: plain, matched, trained. Inputs as eval_scaled.score."""
    from eval_scaled import HEAD, hits, pack
    from eval_trained_attacker import fit

    out = {k: np.zeros((2, len(people)), bool) for k in ("plain", "matched", "trained")}
    for k in (0, 1):
        te, tr = folds == k, folds != k
        head = fit(*HEAD, np.concatenate(anon[:, tr]), np.concatenate(clear[:, tr]), np.tile(people[tr], 2))
        for g in (0, 1):
            p, ids = 1 - g, people[te]
            out["plain"][g, te] = hits(anon[p][te] @ clear[g][te].T, ids, ids)
            out["matched"][g, te] = hits(anon[p][te] @ anon[g][te].T, ids, ids)
            out["trained"][g, te] = hits(head(anon[p][te], clear[g][te], anon[g][te]), ids, ids)
    return {k: {"acc": float(v.mean()), "hits": [pack(v[0]), pack(v[1])]} for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    import extra_anonymizers as xa
    import recognizers as rec
    from eval_finetuned_attacker import parse_key
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                                  score_threshold=0.45, nms_threshold=0.3)

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T, root, names, items = Tools(), Path(tempfile.mkdtemp()) / "all", [], []
    build_train_gallery(args.lfw, root, set(), min_photos=2, cap=2)
    for p in sorted(root.iterdir()):
        v = []
        for f in sorted(p.glob("*.jpg")):
            full = cv2.imread(str(f))
            small = full if args.reid_scale == 1.0 else cv2.resize(full, None, fx=args.reid_scale, fy=args.reid_scale, interpolation=cv2.INTER_AREA)
            a, b = T._detect(full), T._detect(small)
            if a and b:
                v.append((full, a[0], small, b[0]))
        if len(v) == 2:
            names.append(p.name)
            items.append(v)
    n, people = len(names), np.array(names)
    folds = np.random.default_rng(0).permutation(n) % 2
    flat = [v[g] for g in (0, 1) for v in items]
    nets = {"arcface": (rec.load("arcface"), 112), "resnet50": (load_resnet(), 224)}
    clear = {(m, k): e([xa.view(f, b, k, s) for f, b, _, _ in flat]).reshape(2, n, -1) for m, (e, s) in nets.items() for k in VIEWS}
    print(f"{n} people [{time.time() - t0:.0f}s]", flush=True)
    res = {"method": "context", "reid_scale": args.reid_scale, "n_people": n, "folds": folds.tolist(), "views": VIEWS, "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        spec = parse_key(key)
        anon = [T.anonymize(s, b, spec) for _, _, s, b in flat]
        r = {"key": key, "real": {}, "attack": {}}
        if spec.method in ("solid", "blackbox", "avghead", "avgface", "bgonly"):       # pixels that do not depend on the input are covered
            q = {str(k): [] for k in (*VIEWS, "aligned")}
            for _, _, s, b in flat[::8]:
                d = np.abs(T.anonymize(np.full_like(s, 255), b, spec).astype(int) - T.anonymize(np.zeros_like(s), b, spec)).astype(np.uint8)
                for k in VIEWS:
                    q[str(k)].append(xa.view(d, b, k, 112).mean() / 255)
                q["aligned"].append(T._align(d, xa.box_landmarks(b)).mean() / 255)
            r["real"] = {k: float(np.mean(v)) for k, v in q.items()}
        for m, (e, s) in nets.items():
            for k in VIEWS:
                r["attack"][f"{m}_v{k}"] = half(e([xa.view(a, b, k, s) for a, (_, _, _, b) in zip(anon, flat)]).reshape(2, n, -1), clear[m, k], people, folds)
        res["results"].append(r)
        res["complete"] = len(res["results"]) == len(args.keys)
        args.out.write_text(json.dumps(res))
        print(key, r["real"], {k: {a: round(x["acc"], 3) for a, x in v.items()} for k, v in r["attack"].items()}, f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
