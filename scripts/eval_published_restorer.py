"""
eval_published_restorer.py -- GFPGAN v1.4 in front of the recognizer (mock reviews 2026-12-30e to h, R1)
=======================================================================================================
Called by experiments/run_one.sh (method "r31a"). No LLM calls. A published blind face restorer, used as its authors ship it: nothing is trained on
our blurs. The attack is that of eval_restorer.py otherwise: same people, folds, ArcFace, linear head.
  crop     the anonymized frame warped to GFPGAN's 512 px FFHQ template on the landmarks found in it, or on those of an average face in the known box
  restore  GFPGAN, then the known similarity transform from the FFHQ to the ArcFace template
Second photos first: gallery = first photo, probe = second ("one way"). If the time allows, the first photos too, and then the linear head and both directions.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--key", required=True)
    ap.add_argument("--max-minutes", type=float, default=160)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    import extra_anonymizers as xa
    import recognizers as rec
    import third_party as tp
    from eval_finetuned_attacker import parse_key
    from eval_scaled import hits, pack, score
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ARCFACE_TEMPLATE, ReIDEvaluator

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                                  score_threshold=0.45, nms_threshold=0.3)

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T, spec, root = Tools(), parse_key(args.key), Path(tempfile.mkdtemp()) / "test"
    build_train_gallery(args.lfw, root, set(), min_photos=2, cap=2)
    down, _ = cv2.estimateAffinePartial2D(tp.FFHQ, ARCFACE_TEMPLATE, method=cv2.LMEDS)
    names, A, B, C = [], [], [], []
    for p in sorted(root.iterdir()):
        v = []
        for f in sorted(p.glob("*.jpg")):
            full = cv2.imread(str(f))
            frame = full if args.reid_scale == 1.0 else cv2.resize(full, None, fx=args.reid_scale, fy=args.reid_scale, interpolation=cv2.INTER_AREA)
            dc, d = T._detect(full), T._detect(frame)
            if dc and d:
                a = T.anonymize(frame, d[0], spec)
                da = T._detect(a)
                lm = da[1] if da else xa.box_landmarks(d[0])
                M, _ = cv2.estimateAffinePartial2D(lm, tp.FFHQ, method=cv2.LMEDS)
                v.append((cv2.warpAffine(a, M, (512, 512), borderMode=cv2.BORDER_CONSTANT, borderValue=(135, 133, 132)), T._align(a, lm), T._align(full, dc[1])))
        if len(v) == 2:
            names.append(p.name)
            A.append([x[0] for x in v]); B.append([x[1] for x in v]); C.append([x[2] for x in v])   # noqa: E702
    n, people = len(names), np.array(names)
    folds = np.random.default_rng(0).permutation(n) % 2
    e, G = rec.load("arcface"), tp.gfpgan()
    flat = lambda Z: [z[g] for g in (0, 1) for z in Z]          # noqa: E731
    clear, anon = e(flat(C)).reshape(2, n, -1), e(flat(B)).reshape(2, n, -1)
    res = {"method": "published_restorer", "model": "GFPGANv1.4", "weights": tp.sha("gfpgan.pth"), "commits": tp.COMMITS, "reid_scale": args.reid_scale,
           "setting": args.key, "n_people": n, "folds": folds.tolist(), "unrestored": score(anon, clear, people, folds), "complete": False}
    print(f"{n} people [{time.time() - t0:.0f}s]", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rest = np.zeros_like(clear)
    for g in (1, 0):
        for i in range(0, n, 16):
            if (time.time() - t0) / 60 > args.max_minutes:
                print("time limit, stopping", flush=True)
                return
            rest[g, i:i + 16] = e([cv2.warpAffine(y, down, (112, 112), flags=cv2.INTER_AREA) for y in G([a[g] for a in A[i:i + 16]], 1)])
            if i % 160 == 0:
                print(f"photo {g} {i} [{time.time() - t0:.0f}s]", flush=True)
        if g == 1:
            h = np.zeros(n, bool)
            for k in (0, 1):
                t = folds == k
                h[t] = hits(rest[1][t] @ clear[0][t].T, people[t], people[t])
            res["one_way"] = {"raw_clear_half": {"acc": float(h.mean()), "hits": pack(h)}}
            args.out.write_text(json.dumps(res))
            print(args.key, "one way", round(h.mean(), 4), flush=True)
    res["restored"], res["complete"], res["minutes"] = score(rest, clear, people, folds), True, (time.time() - t0) / 60
    args.out.write_text(json.dumps(res))
    print(args.key, {k: {a: round(x["acc"], 4) for a, x in res[k].items()} for k in ("unrestored", "restored")}, flush=True)


if __name__ == "__main__":
    main()
