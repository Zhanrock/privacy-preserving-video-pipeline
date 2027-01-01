"""
eval_tracking.py -- do tracking and counting still work on anonymized video? (mock review 2026-12-30f, R3)
==========================================================================================================
Called by experiments/run_one.sh (method "r30i"). No LLM calls, no recognizers.

ChokePoint P1E, 12 sequences, every STRIDE-th full 800 x 600 frame (scaled so that the median face is 29 px for the small size).
  anonymizer  every face YuNet finds on the clear full-size frame at the low threshold 0.3 (so that what a consumer could find is covered)
  consumers   YuNet (0.45), RetinaFace (0.5) and YOLOX-S persons (0.5) on the released frame, each followed by the same tracker:
              constant velocity, greedy matching by IoU >= 0.2, a track ends after MAX_GAP frames without a match, tracks of >= MIN_LEN count
  truth       the data set's eye positions with person numbers
  coverage    share of annotated person-frames whose eye midpoint lies in a box of a counted track
  count error |counted tracks - people| / people per sequence, mean over sequences; people = persons annotated in >= MIN_LEN used frames
  one track   share of these people covered by exactly one counted track
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STRIDE, MAX_GAP, MIN_LEN, MIN_IOU, SMALL = 2, 8, 5, 0.2, 29 / 80


def iou(a, b):
    """Boxes x, y, w, h."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / (a[2] * a[3] + b[2] * b[3] - i) if i > 0 else 0.0


def track(frames):
    """frames: list of (time index, [boxes]). Returns a list of tracks, each a list of (time index, box)."""
    live, done = [], []
    for t, boxes in frames:
        done += [k for k in live if t - k[-1][0] > MAX_GAP]
        live = [k for k in live if t - k[-1][0] <= MAX_GAP]
        pred = []
        for k in live:
            (t1, b1), (t0, b0) = k[-1], k[-2] if len(k) > 1 else k[-1]
            v = [(p - q) / (t1 - t0) if t1 > t0 else 0.0 for p, q in zip(b1[:2], b0[:2])]
            pred.append((b1[0] + v[0] * (t - t1), b1[1] + v[1] * (t - t1), b1[2], b1[3]))
        used_k, used_b = set(), set()
        for s, i, j in sorted(((iou(p, b), i, j) for i, p in enumerate(pred) for j, b in enumerate(boxes)), reverse=True):
            if s >= MIN_IOU and i not in used_k and j not in used_b:
                live[i].append((t, tuple(boxes[j])))
                used_k.add(i)
                used_b.add(j)
        live += [[(t, tuple(b))] for j, b in enumerate(boxes) if j not in used_b]
    return [k for k in done + live if len(k) >= MIN_LEN]


def measure(tracks, truth):
    """truth: {(time index, person): (x, y)}."""
    at = defaultdict(list)
    for i, k in enumerate(tracks):
        for t, b in k:
            at[t].append((i, b))
    n, hit, by, seen = defaultdict(int), 0, defaultdict(set), 0
    for (t, p), (x, y) in truth.items():
        n[p] += 1
    people = {p for p, c in n.items() if c >= MIN_LEN}
    for (t, p), (x, y) in truth.items():
        on = [i for i, b in at[t] if b[0] <= x <= b[0] + b[2] and b[1] <= y <= b[1] + b[3]]
        seen += 1
        hit += bool(on)
        by[p].update(on)
    return {"people": len(people), "tracks": len(tracks), "person_frames": seen, "covered": hit, "one_track": sum(len(by[p]) == 1 for p in people)}


def sequences(archives):
    """Yields (sequence, iterator of (frame number, image)) from <session>.tar.xz / <sequence>.tar.xz / .../<frame>.jpg."""
    def read(data):
        with tarfile.open(fileobj=io.BytesIO(data)) as u:
            for q in u:
                p = PurePosixPath(q.name)
                if q.isfile() and p.suffix.lower() in (".jpg", ".png", ".pgm") and p.stem.isdigit() and int(p.stem) % STRIDE == 0:
                    yield int(p.stem), cv2.imdecode(np.frombuffer(u.extractfile(q).read(), np.uint8), cv2.IMREAD_COLOR)
    for a in archives:
        with tarfile.open(a) as t:
            for m in t:
                if m.isfile() and ".tar" in m.name:
                    yield PurePosixPath(m.name).name.split(".tar")[0], read(t.extractfile(m).read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with groundtruth and P1E_S*.tar.xz")
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--key", required=True)
    ap.add_argument("--portal", default="P1E")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1, help="every parts-th sequence (run 2026-12-31-a)")
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    import extra_anonymizers as xa
    from eval_finetuned_attacker import parse_key
    from eval_fullframe import eyes
    from eval_person_utility import YOLOX_PATH, Yolox
    from privacy_pipeline.anonymizer.detectors import create_face_detector
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    class Tools(ReIDEvaluator):
        def __init__(self):
            pass

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T, spec = Tools(), parse_key(args.key)
    path = str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx")

    def yunet(threshold):
        d = cv2.FaceDetectorYN.create(path, "", (320, 320), score_threshold=threshold, nms_threshold=0.3)

        def run(im):
            d.setInputSize(im.shape[1::-1])
            f = d.detect(im)[1]
            return [] if f is None else [tuple(map(float, r[:4])) for r in f]
        return run

    ret, yolox = create_face_detector("retinaface", padding=0), Yolox(YOLOX_PATH)
    cover = yunet(0.3)
    consumers = {"yunet": yunet(0.45), "retinaface": lambda im: [(q.x, q.y, q.w, q.h) for q in ret.detect(im)],
                 "person": lambda im: [(a, b, c - a, d - b) for a, b, c, d in yolox(im)]}
    f = 1.0 if args.reid_scale == 1.0 else SMALL
    res = {"method": "tracking", "key": args.key, "reid_scale": args.reid_scale, "stride": STRIDE, "complete": False, "sequences": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    late = False
    for i, (seq, ims) in enumerate(sequences(sorted(args.data.glob(f"{args.portal}_S*.tar.xz")))):
        if i % args.parts != args.part:
            continue
        E = {(n // STRIDE, p): (x * f, y * f) for (_, n, p), (x, y) in eyes(args.data / "groundtruth.tar.xz", {seq}).items() if n % STRIDE == 0}
        assert E, f"no annotation for {seq}"
        found, n_faces = {c: [] for c in consumers}, 0
        used = set()
        for n, im in ims:
            if (time.time() - t0) / 60 > args.max_minutes:
                late = True
                break
            faces = cover(im)
            im = im if f == 1.0 else cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            for x, y, w, h in faces:
                b = tuple(int(round(v * f)) for v in (x, y, w, h))
                x0, y0 = max(b[0], 0), max(b[1], 0)
                b = (x0, y0, min(b[0] + b[2], im.shape[1]) - x0, min(b[1] + b[3], im.shape[0]) - y0)
                if b[2] >= 4 and b[3] >= 4:
                    im = T.anonymize(im, b, spec)
                    n_faces += 1
            used.add(n // STRIDE)
            for c, d in consumers.items():
                found[c].append((n // STRIDE, d(im)))
        if late:
            print("time limit, stopping", flush=True)
            break
        truth = {k: v for k, v in E.items() if k[0] in used}
        res["sequences"][seq] = {"frames": len(used), "faces_anonymized": n_faces, **{c: measure(track(sorted(v)), truth) for c, v in found.items()}}
        args.out.write_text(json.dumps(res))
        print(seq, res["sequences"][seq], f"[{time.time() - t0:.0f}s]", flush=True)
    res["complete"] = not late and len(res["sequences"]) > 0
    args.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
