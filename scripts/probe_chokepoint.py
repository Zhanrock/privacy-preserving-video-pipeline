"""
probe_chokepoint.py -- what is inside the ChokePoint archives, and do our models work on it?
===========================================================================================
Called by experiments/run_one.sh (method "chokepoint_probe"). No LLM calls, no privacy result.

ChokePoint (Wong et al., CVPR Workshops 2011; CC BY-NC 4.0 on Zenodo, record 815657) is real
surveillance video of people walking through two portals, the candidate second dataset.
Its archive layout and eye-position format are not documented on the pages we could read, so
this job records them and the YuNet detection rate before an evaluation is written.
Only file names and counts are stored, never images.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", type=Path, nargs="+")
    ap.add_argument("--every", type=int, default=25, help="run the detector on every n-th image")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                    score_threshold=0.45, nms_threshold=0.3)
    res = {"method": "chokepoint_probe", "archives": {}}
    for a in args.archives:
        folders, names, texts, sizes, widths, seen, found = Counter(), [], {}, Counter(), [], 0, 0
        nested = []
        with tarfile.open(a) as t:
            for i, m in enumerate(x for x in t if x.isfile()):
                p = PurePosixPath(m.name)
                folders[str(p.parent)] += 1
                if i < 5:
                    names.append(m.name)
                if p.suffix.lower() in (".xml", ".txt") and len(texts) < 3:
                    b = t.extractfile(m).read().decode("utf-8", "replace")
                    k = b.find("<person")
                    texts[m.name] = {"head": b[:500], "first_person": b[max(0, k - 100):k + 400] if k >= 0 else None}
                if p.suffix.lower() in (".xz", ".tar", ".zip", ".gz"):
                    nested.append(m.name)
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".pgm", ".bmp") and i % args.every == 0:
                    im = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                    if im is None:
                        continue
                    sizes[str(im.shape)] += 1
                    det.setInputSize((im.shape[1], im.shape[0]))
                    _, f = det.detect(im)
                    seen += 1
                    if f is not None and len(f):
                        found += 1
                        widths.append(float(max(x[2] for x in f)))
        res["archives"][a.name] = {"n_files": sum(folders.values()), "n_folders": len(folders),
                                   "folders": dict(list(sorted(folders.items()))[:60]), "first_files": names,
                                   "texts": texts, "nested": nested[:20], "image_shapes": dict(sizes.most_common(5)),
                                   "images_checked": seen, "with_face": found,
                                   "face_width_px": widths and np.percentile(widths, [5, 25, 50, 75, 95]).tolist()}
        print(a.name, json.dumps(res["archives"][a.name])[:1500], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
