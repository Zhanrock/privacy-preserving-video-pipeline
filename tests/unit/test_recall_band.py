"""Face-size band for small-face recall (mock review 1, S1; 2026-12-19)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_detectors as bd  # noqa: E402


class Fixed:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, frame):
        from types import SimpleNamespace
        return [SimpleNamespace(x=x, y=y, w=w, h=h, confidence=0.9) for x, y, w, h in self.boxes]


def _face(x, y, w, h):
    return {"x": x, "y": y, "w": w, "h": h, "blur": 0, "occlusion": 0}


def test_in_band():
    assert bd.in_band(40, 40, 40)
    assert not bd.in_band(39, 60, 40)
    assert bd.in_band(20, 30, 20, 40)
    assert not bd.in_band(20, 40, 20, 40)   # ceiling exclusive, on the larger side
    assert not bd.in_band(19, 30, 20, 40)


def test_run_detector_band(tmp_path):
    img = tmp_path / "a.jpg"
    cv2.imwrite(str(img), np.zeros((400, 400, 3), np.uint8))
    gt = [_face(10, 10, 30, 30), _face(200, 200, 80, 80)]
    det = Fixed([(10, 10, 30, 30)])            # finds only the small face
    default = bd.run_detector(det, [(img, gt)])["summary"]
    assert default["total_gt_faces"] == 1 and default["overall_recall"] == 0.0
    small = bd.run_detector(det, [(img, gt)], min_face_px=20, max_face_px=40)["summary"]
    assert small["total_gt_faces"] == 1 and small["overall_recall"] == 1.0


def test_load_entries_floor(tmp_path):
    gt = {"0--a/x.jpg": [_face(0, 0, 25, 25)], "0--a/y.jpg": [_face(0, 0, 50, 50)]}
    (tmp_path / "0--a").mkdir()
    for k in gt:
        cv2.imwrite(str(tmp_path / k), np.zeros((60, 60, 3), np.uint8))
    assert len(bd.load_entries(gt, tmp_path, 10, 0)) == 1
    assert len(bd.load_entries(gt, tmp_path, 10, 0, min_raw_px=20)) == 2
