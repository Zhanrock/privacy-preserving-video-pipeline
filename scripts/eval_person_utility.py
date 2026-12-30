"""
eval_person_utility.py -- does face anonymization hurt person-level analytics? (mock review 1, M4)
==================================================================================================
Called by experiments/run_one.sh (method "person_utility"). No LLM calls, no recognizers.

The paper's utility is face re-detection. Counting, tracking and occupancy use person detections, which
see the whole body. This measures how far each anonymization setting changes person detections:

  * images: WIDER FACE val, the same listing as the recall runs (every image with a face of at least 40 px,
    seed 42), first --max-images, each scaled so its longer side is 640 px;
  * anonymization: every annotated face (ground truth, at least 8 px after scaling) is anonymized with the
    setting, so the result does not depend on a face detector's misses (the worst case for utility);
  * person detectors: YOLOX-S (COCO, OpenCV model zoo ONNX, class "person", score >= 0.5, NMS 0.45) when its
    model file is present, and OpenCV's HOG pedestrian detector (no download) always;
  * agreement: person boxes found on the clear image are the reference; a reference box is kept when the
    same detector finds a box with IoU >= 0.5 on the anonymized image. agreement = kept / reference.
    Also the ratio of person counts (anonymized / clear).
  * self-check of the YOLOX decoding: share of clear-image YOLOX person boxes that contain an annotated face
    centre (a broken decoder gives about zero).
2026-12-25-a (mock review 2, S1): --pad overrides each setting's padding (0, or a fraction of the face width) and
--min-anon-face anonymizes only annotated faces at least that wide, to test whether the person-detection cost comes from
the padding blanking bodies and neighbours around small faces.
Settings: the audit grid and the best configuration of every search in --runs, at both face scales
(eval_attackers.settings), plus the three practitioner defaults of 2026-12-18-a. Only rates are stored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

YOLOX_PATH = REPO_ROOT / "models" / "object_detection_yolox_2022nov.onnx"
SIZE = 640
MIN_FACE = 8


def iou_xyxy(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def agreement(ref, test, thr=0.5) -> int:
    """Number of reference boxes matched one-to-one (greedy by IoU) by a test box with IoU >= thr."""
    pairs = sorted(((iou_xyxy(r, t), i, j) for i, r in enumerate(ref) for j, t in enumerate(test)), reverse=True)
    used_r, used_t, n = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_r or j in used_t:
            continue
        used_r.add(i)
        used_t.add(j)
        n += 1
    return n


def matched(ref, test, thr=0.5) -> set:
    """Indices of reference boxes matched one-to-one (greedy by IoU) by a test box with IoU >= thr."""
    pairs = sorted(((iou_xyxy(r, t), i, j) for i, r in enumerate(ref) for j, t in enumerate(test)), reverse=True)
    used_r, used_t = set(), set()
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_r or j in used_t:
            continue
        used_r.add(i)
        used_t.add(j)
    return used_r


BINS = ("none", "small", "mid", "large")   # largest anonymized face (width) whose centre is inside the person box


def face_bin(person, faces) -> str:
    """Bin of a person box by the widest anonymized face whose centre lies inside it: none, <16, 16-39, >=40 px."""
    w = [fw for fx, fy, fw, fh in faces if person[0] <= fx + fw / 2 <= person[2] and person[1] <= fy + fh / 2 <= person[3]]
    if not w:
        return "none"
    m = max(w)
    return "small" if m < 16 else "mid" if m < 40 else "large"


def yolox_grids(size=SIZE, strides=(8, 16, 32)):
    g, s = [], []
    for st in strides:
        n = size // st
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        g.append(np.stack((xv, yv), 2).reshape(-1, 2))
        s.append(np.full((n * n, 1), st))
    return np.concatenate(g).astype(np.float32), np.concatenate(s).astype(np.float32)


GRIDS, STRIDES = yolox_grids()


def yolox_decode(raw, ratio, score_thr=0.5, nms_thr=0.45):
    """raw: (8400, 85) YOLOX head output (xy offsets, log wh, objectness, 80 class scores) for a 640 input
    letterboxed with `ratio`. Returns person boxes [x0, y0, x1, y1] in original image pixels."""
    xy = (raw[:, :2] + GRIDS) * STRIDES
    wh = np.exp(raw[:, 2:4]) * STRIDES
    score = raw[:, 4] * raw[:, 5]                     # objectness x P(person); COCO class 0
    keep = score >= score_thr
    if not keep.any():
        return []
    xy, wh, score = xy[keep], wh[keep], score[keep]
    boxes = np.concatenate((xy - wh / 2, wh), 1) / ratio  # x, y, w, h
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), score_thr, nms_thr)
    idx = np.array(idx).reshape(-1)
    return [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes[idx]]


class Yolox:
    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, im):
        h, w = im.shape[:2]
        r = min(SIZE / h, SIZE / w)
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        rs = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        pad[:rs.shape[0], :rs.shape[1]] = rs
        out = self.sess.run(None, {self.inp: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        return yolox_decode(out.reshape(-1, out.shape[-1]), r)


class Hog:
    def __init__(self):
        self.h = cv2.HOGDescriptor()
        self.h.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def __call__(self, im):
        rects, w = self.h.detectMultiScale(im, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        w = np.array(w).reshape(-1)
        idx = np.array(cv2.dnn.NMSBoxes([list(map(float, r)) for r in rects], w.tolist(), 0.0, 0.45)).reshape(-1)
        return [[r[0], r[1], r[0] + r[2], r[1] + r[3]] for r in np.array(rects)[idx]]


def face_spec(spec, box, pad_mode: str):
    """The AnonSpec applied to one face: the setting's own padding ("own"), padding 0 ("0"), or padding equal to a
    fraction of the face width ("rel0.15" -> round(0.15 * w))."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec
    if pad_mode == "own":
        return spec
    if pad_mode == "0":
        pad = 0
    elif pad_mode.startswith("rel"):
        pad = int(round(float(pad_mode[3:]) * box[2]))
    else:
        raise ValueError(pad_mode)
    return AnonSpec(spec.method, spec.strength, spec.mode, pad)


def anon_faces(boxes, min_face: int):
    """Annotated faces that get anonymized: width and height at least min_face px."""
    return [b for b in boxes if b[2] >= min_face and b[3] >= min_face]


def settings_all(runs) -> list:
    from eval_attackers import settings
    from privacy_pipeline.attacks.reid_eval import AnonSpec
    out = {}
    for sc in (1.0, 0.3):
        for spec, searches in settings(runs, sc):
            out.setdefault(spec.key, (spec, []))[1].extend({**s, "scale": sc} for s in searches)
    for d in (AnonSpec("gaussian", 70, "relative", 15), AnonSpec("pixelate", 8, "relative", 15),
              AnonSpec("gaussian", 100, "relative", 25)):
        out.setdefault(d.key, (d, []))
    return [out[k] for k in sorted(out)]


def load_images(max_images):
    import benchmark_detectors as bd
    gt = bd.parse_widerface_gt(bd.WIDER_VAL_GT)
    entries = bd.load_entries(gt, bd.WIDER_VAL_IMAGES, max_images=max_images, seed=42)
    out = []
    for p, faces in entries:
        im = cv2.imread(str(p))
        if im is None:
            continue
        s = SIZE / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        boxes = [(int(round(f["x"] * s)), int(round(f["y"] * s)), int(round(f["w"] * s)), int(round(f["h"] * s)))
                 for f in faces]
        out.append((im, [b for b in boxes if b[2] >= MIN_FACE and b[3] >= MIN_FACE]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", default=[])
    ap.add_argument("--keys", nargs="+", default=None, help="2026-12-30-a: score these setting keys instead of the settings of --runs")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--max-images", type=int, default=400)
    ap.add_argument("--max-minutes", type=float, default=160)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--breakdown", action="store_true",
                    help="2026-12-20-a: also agreement by face-size bin of the person box and at IoU 0.3")
    ap.add_argument("--pad", default="own", help="2026-12-25-a: own | 0 | rel<fraction of face width>")
    ap.add_argument("--min-anon-face", type=int, default=MIN_FACE, help="2026-12-25-a: anonymize only faces at least this wide and high")
    args = ap.parse_args()
    t0 = time.time()

    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    import extra_anonymizers as xa
    from eval_finetuned_attacker import parse_key

    class Tools(ReIDEvaluator):
        def __init__(self):
            pass

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T = Tools()
    dets = {"hog": Hog()}
    if YOLOX_PATH.exists():
        dets = {"yolox": Yolox(YOLOX_PATH), **dets}
    imgs = load_images(args.max_images)
    imgs = [(im, anon_faces(b, args.min_anon_face)) for im, b in imgs]
    ref = {k: [d(im) for im, _ in imgs] for k, d in dets.items()}
    check = None
    if "yolox" in ref:
        cen = [[(x + w / 2, y + h / 2) for x, y, w, h in b] for _, b in imgs]
        tot = sum(len(r) for r in ref["yolox"])
        hit = sum(any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for cx, cy in c) for r, c in zip(ref["yolox"], cen) for p in r)
        check = {"yolox_person_boxes": tot, "with_face_centre": hit / max(tot, 1)}
    print(f"{len(imgs)} images, {sum(len(b) for _, b in imgs)} faces; reference persons " +
          ", ".join(f"{k} {sum(map(len, v))}" for k, v in ref.items()) + f"; check {check}; {time.time() - t0:.0f}s", flush=True)

    todo = [(parse_key(k), []) for k in args.keys] if args.keys else settings_all(args.runs)
    bins_ref = None
    if args.breakdown:
        bins_ref = {k: {b: sum(face_bin(p, fb) == b for r, (_, fb) in zip(v, imgs) for p in r) for b in BINS}
                    for k, v in ref.items()}
        print(f"reference boxes by face bin: {bins_ref}", flush=True)
    res = {"method": "person_utility_bins" if args.breakdown else "person_utility", "bins_ref": bins_ref, "part": args.part, "parts": args.parts,
           "pad_mode": args.pad, "min_anon_face": args.min_anon_face, "n_settings_total": len(todo),
           "n_images": len(imgs), "n_faces": sum(len(b) for _, b in imgs), "detectors": list(dets),
           "n_ref": {k: sum(map(len, v)) for k, v in ref.items()}, "yolox_check": check,
           "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mine = todo[args.part::args.parts]
    for spec, searches in mine:
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit, stopping", flush=True)
            break
        row = {}
        tests = {k: [] for k in dets}
        for k, d in dets.items():
            kept = cnt = 0
            for (im, boxes), r in zip(imgs, ref[k]):
                a = im
                for b in boxes:
                    a = T.anonymize(a, b, face_spec(spec, b, args.pad))
                t = d(a) if spec.method != "clear" else r
                tests[k].append(t)
                kept += agreement(r, t)
                cnt += len(t)
            n = max(sum(map(len, ref[k])), 1)
            row[k] = {"agreement": kept / n, "count_ratio": cnt / n}
            if args.breakdown:
                kb = dict.fromkeys(BINS, 0)
                k03 = 0
                for (im, boxes), r in zip(imgs, ref[k]):
                    t = tests[k].pop(0)
                    hit = matched(r, t)
                    k03 += len(matched(r, t, 0.3))
                    for i, p in enumerate(r):
                        kb[face_bin(p, boxes)] += i in hit
                row[k]["agreement_iou03"] = k03 / n
                row[k]["agreement_bins"] = {b: (kb[b] / bins_ref[k][b] if bins_ref[k][b] else None) for b in BINS}
        res["results"].append({"spec": asdict(spec), "key": spec.key, "searches": searches, "person": row})
        res["complete"] = len(res["results"]) == len(mine)
        args.out.write_text(json.dumps(res, default=str))
        print(f"{spec.key}: " + " ".join(f"{k} agree {v['agreement']:.3f} count {v['count_ratio']:.3f}" for k, v in row.items())
              + f" [{time.time() - t0:.0f}s]", flush=True)
    if not mine:
        res["complete"] = True
        args.out.write_text(json.dumps(res))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
