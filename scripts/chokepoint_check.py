"""
chokepoint_check.py -- is the detection collapse on ChokePoint a property of the video, or of the crop format?
==============================================================================================================
Called by experiments/run_one.sh (method "chokepoint_check"). No LLM calls, no recognizers: detection only.

Run 2026-12-17-c found that settings tuned on LFW keep 1.7 % (native) and 3.0 % (29 px) of ChokePoint faces detectable,
against about 81 % on LFW. ChokePoint probes are tight 96x96 grey crops (face about 66 px) padded by replicating the
border; LFW photos are 250x250 with hair, shoulders and background around the face. Once the face is blurred, the
detector may rely on that context. This script re-detects the anonymized faces under formats that separate the two:

  cp_replicate  ChokePoint crop, 48 px replicated border (the 17-c format; sanity check against 17-c)
  cp_constant   ChokePoint crop, 48 px mid-grey border
  lfw_full      LFW photo, grey, scaled to the probes' median face width (the 17-c distractor format)
  lfw_tight     the same LFW photo cut to a ChokePoint-like crop (face box widened by 96/66, square), then a 48 px
                replicated border: LFW faces in ChokePoint's format
Also stored: sharpness (variance of the Laplacian on the face box, clear faces) of ChokePoint probes and LFW faces at
the same width, so motion blur can be compared.

A face counts as detected when YuNet finds a box with IoU >= 0.5 against the clear face's box, as in eval_chokepoint.
Settings: the audit grid and the best configuration of every 2026-12-16-a search (eval_attackers.settings).
Only rates are stored.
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

from eval_chokepoint import BORDER, TARGET_SMALL, grey, read_tracks  # noqa: E402
from eval_trained_attacker import build_train_gallery  # noqa: E402

CROP_RATIO = 96 / 66          # ChokePoint crop width over its median face width (17-c: 66 px faces in 96 px crops)
MAX_LFW = 600


def sharpness(im, box) -> float:
    x, y, w, h = [int(round(v)) for v in box]
    g = cv2.cvtColor(im[max(y, 0):y + h, max(x, 0):x + w], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) if g.size else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=Path, required=True)
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--max-lfw", type=int, default=MAX_LFW)
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    from eval_attackers import settings
    from privacy_pipeline.attacks.reid_eval import AnonSpec, ReIDEvaluator, _iou

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "",
                                                  (320, 320), score_threshold=0.45, nms_threshold=0.3)

    T = Tools()

    def located(ims):
        out = []
        for x in ims:
            d = T._detect(x)
            if d is not None:
                out.append((x, d[0]))
        return out

    # ChokePoint probes, as in eval_chokepoint (native size, or scaled to TARGET_SMALL px)
    raw = [x for v in read_tracks(args.faces).values() for x in v]
    rep = [cv2.copyMakeBorder(x, *[BORDER] * 4, cv2.BORDER_REPLICATE) for x in raw]
    native_px = float(np.median([d[0][2] for x in rep for d in [T._detect(x)] if d is not None]))
    f = 1.0 if args.reid_scale == 1.0 else TARGET_SMALL / native_px
    rs = (lambda im: im) if f == 1.0 else (lambda im: cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    con = [cv2.copyMakeBorder(x, *[BORDER] * 4, cv2.BORDER_CONSTANT, value=(128, 128, 128)) for x in raw]
    sets = {"cp_replicate": located([rs(x) for x in rep]), "cp_constant": located([rs(x) for x in con])}
    px = float(np.median([b[2] for _, b in sets["cp_replicate"]]))

    # LFW, grey, first photo of each person, scaled to the probes' face width; then cut to ChokePoint's format
    folder = Path(tempfile.mkdtemp()) / "all"
    build_train_gallery(args.lfw, folder, set(), min_photos=2, cap=1)
    full, tight = [], []
    for p in sorted(folder.iterdir())[: args.max_lfw]:
        im = grey(cv2.imread(str(next(p.glob("*.jpg")))))
        d = T._detect(im)
        if d is None:
            continue
        s = px / d[0][2]
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        d = T._detect(im)
        if d is None:
            continue
        x, y, w, h = d[0]
        side = int(round(max(w, h) * CROP_RATIO))
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        padded = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_REPLICATE)
        crop = padded[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
        full.append(im)
        tight.append(cv2.copyMakeBorder(crop, *[BORDER] * 4, cv2.BORDER_REPLICATE))
    sets["lfw_full"] = located(full)
    sets["lfw_tight"] = located(tight)
    sharp = {k: float(np.median([sharpness(x, b) for x, b in v])) for k, v in sets.items()}
    print(f"probes {len(raw)}, face {native_px:.0f} px native, {px:.0f} px used; " + ", ".join(
        f"{k} {len(v)} located" for k, v in sets.items()) + f"; sharpness {sharp}; {time.time() - t0:.0f}s", flush=True)

    todo = settings(args.runs, args.reid_scale)
    res = {"method": "chokepoint_check", "reid_scale": args.reid_scale, "part": args.part, "parts": args.parts,
           "n_settings_total": len(todo), "native_face_px": native_px, "median_face_px": px,
           "n": {k: len(v) for k, v in sets.items()}, "sharpness_median": sharp, "crop_ratio": CROP_RATIO,
           "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mine = todo[args.part::args.parts]
    for spec, searches in mine:
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit, stopping", flush=True)
            break
        rate = {}
        for k, v in sets.items():
            hit = 0
            for im, box in v:
                d = T._detect(T.anonymize(im, box, spec))
                hit += d is not None and _iou(d[0], box) >= 0.5
            rate[k] = hit / max(len(v), 1)
        res["results"].append({"spec": asdict(spec), "key": spec.key, "searches": searches, "detected": rate})
        res["complete"] = len(res["results"]) == len(mine)
        args.out.write_text(json.dumps(res, default=str))
        print(f"{spec.key}: " + " ".join(f"{k}={v:.3f}" for k, v in rate.items()) + f" [{time.time() - t0:.0f}s]", flush=True)
    if not mine:
        args.out.write_text(json.dumps({**res, "complete": True}))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
