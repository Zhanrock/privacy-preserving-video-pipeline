"""
make_average_face.py -- the picture that the average-face mask draws (run 2026-12-30-a)
=======================================================================================
The mean of the LFW people with exactly one photo, none of whom is ever a probe or a gallery entry: YuNet finds the face, a
similarity transform moves its five landmarks to their mean position inside the face box, and the pixels are averaged. The
picture has the shape of the mean face box. Averaging thousands of people leaves no individual.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

W = 128


def average(faces):
    """faces: [(image, box, landmarks)] -> BGR picture W px wide in the mean aspect ratio."""
    H = int(round(W * np.mean([b[3] / b[2] for _, b, _ in faces])))
    rel = np.mean([(lm - np.array(b[:2])) / np.array(b[2:]) for _, b, lm in faces], 0)
    dst, acc = (rel * [W, H]).astype(np.float32), np.zeros((H, W, 3))
    for im, _, lm in faces:
        M, _ = cv2.estimateAffinePartial2D(np.asarray(lm, np.float32), dst, method=cv2.LMEDS)
        acc += cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return np.round(acc / len(faces)).astype(np.uint8)


def main():
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                                  score_threshold=0.45, nms_threshold=0.3)

    T, root = Tools(), Path(tempfile.mkdtemp())
    build_train_gallery(args.lfw, root / "test", set(), min_photos=2, cap=2)
    build_train_gallery(args.lfw, root / "one", {p.name for p in (root / "test").iterdir()}, min_photos=1, cap=1)
    faces = []
    for f in sorted((root / "one").glob("*/*.jpg")):
        im = cv2.imread(str(f))
        d = T._detect(im)
        if d is not None:
            faces.append((im, d[0], d[1]))
    out = average(faces)
    cv2.imwrite(str(args.out), out)
    print(f"average of {len(faces)} faces, {out.shape[1]} x {out.shape[0]} px -> {args.out}")


if __name__ == "__main__":
    main()
