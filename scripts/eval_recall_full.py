"""
eval_recall_full.py -- detector recall on all of WIDER FACE val, for every threshold
====================================================================================
Called by experiments/run_one.sh (method "recall_full"). No LLM calls.

The searches measure recall on 30 usable images. This measures it on every usable
validation image. Each detector runs once at confidence 0.3; a higher threshold only
drops detections (non-maximum suppression is greedy by score, so a box that survives at
0.3 survives at any threshold below its own score), so all thresholds come from one pass.
The shortcut is checked against a direct run at 0.6 on a small sample. Haar has no threshold.
Same image scaling, 40 px face minimum and IoU rule as benchmark_detectors.run_detector.

2026-12-19 (mock review 1, S1): --min-px / --max-px restrict the ground truth to a face-size
band after scaling (method "recall_small": 20-40 px), so the 29 px privacy score can use the
recall of faces near that size. With a band, every val image with a face of at least
--min-px raw pixels is listed (the default list needs one of 40 px).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DETECTORS = ("yunet", "retinaface", "haar_cascade")


class Recorder:
    """Wraps a detector and keeps each image's regions, in the order run_detector asks for them."""

    def __init__(self, det):
        self.det, self.regions = det, []

    def detect(self, frame):
        self.regions.append(self.det.detect(frame))
        return self.regions[-1]


class Replay:
    def __init__(self, regions, conf):
        self.it, self.conf = iter(regions), conf

    def detect(self, frame):
        return [r for r in next(self.it) if r.confidence >= self.conf]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, help="index into DETECTORS")
    ap.add_argument("--max-images", type=int, default=100000)
    ap.add_argument("--min-px", type=int, default=None, help="face size floor after scaling (default 40)")
    ap.add_argument("--max-px", type=int, default=None, help="face size ceiling after scaling, exclusive")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import functools
    import textgrad_pipeline_v2 as tgp
    import benchmark_detectors as bd
    from privacy_pipeline.anonymizer.detectors import create_face_detector

    name = DETECTORS[args.part]
    yunet = str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx")

    def build(conf):
        kw = {} if name == "haar_cascade" else {"conf_threshold": conf}
        if name == "yunet":
            kw["model_path"] = yunet
        return create_face_detector(name, padding=0, **kw)

    banded = args.min_px is not None or args.max_px is not None
    run_detector = functools.partial(bd.run_detector, min_face_px=args.min_px, max_face_px=args.max_px)
    if banded:
        gt = bd.parse_widerface_gt(bd.WIDER_VAL_GT)
        sample = bd.load_entries(gt, bd.WIDER_VAL_IMAGES, max_images=args.max_images, seed=42,
                                 min_raw_px=args.min_px)
    else:
        sample = tgp._load_grounding_sample(args.max_images, 42)
    keep = ("overall_recall", "total_gt_faces", "total_tp", "images_tested")
    rec = Recorder(build(0.3))
    first = run_detector(rec, sample)
    res = {"method": "recall_small" if banded else "recall_full", "detector": name,
           "band_px": [args.min_px, args.max_px] if banded else None, "n_listed": len(sample), "curve": {}, "check": None,
           "per_image_at_0.3": [[x["tp"], x["total_gt"]] for x in first["per_image"]]}
    confs = [None] if name == "haar_cascade" else [round(0.3 + 0.01 * i, 2) for i in range(61)]
    if confs == [None]:
        res["curve"]["any"] = {k: first["summary"][k] for k in keep}
    else:
        # run_detector reads every image again, so thresholds go in coarse steps
        for c in confs[::5]:
            res["curve"][f"{c:.2f}"] = {k: run_detector(Replay(rec.regions, c), sample)["summary"][k] for k in keep}
            print(name, c, res["curve"][f"{c:.2f}"], flush=True)
        small = sample[:60]
        r2 = Recorder(build(0.3))
        run_detector(r2, small)
        res["check"] = {"direct": run_detector(build(0.6), small)["summary"]["overall_recall"],
                        "replayed": run_detector(Replay(r2.regions, 0.6), small)["summary"]["overall_recall"]}
        print("check", res["check"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
