"""The average-face mask must not let any pixel of the masked region through (scripts/extra_anonymizers.py)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import extra_anonymizers as xa  # noqa: E402
from eval_finetuned_attacker import parse_key  # noqa: E402


@pytest.fixture
def picture(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), np.random.default_rng(0).integers(0, 255, (160, 128, 3), dtype=np.uint8))
    return str(p)


@pytest.mark.parametrize("box", [(40, 30, 50, 60), (-5, 70, 40, 45), (90, 80, 40, 50)])
def test_region_does_not_depend_on_the_person(picture, box):
    spec, g = xa.ExtraSpec("avgface", 0, padding=8), np.random.default_rng(1)
    a = g.integers(0, 255, (120, 120, 3), dtype=np.uint8)
    b = a.copy()
    x1, y1, x2, y2 = xa._region(a, box, 8)
    b[y1:y2, x1:x2] = g.integers(0, 255, (y2 - y1, x2 - x1, 3), dtype=np.uint8)
    ya, yb = (xa.average_face_mask(z, box, spec, picture) for z in (a, b))
    assert np.array_equal(ya, yb)
    keep = np.ones(a.shape[:2], bool)
    keep[y1:y2, x1:x2] = False
    assert np.array_equal(ya[keep], a[keep])
    assert (ya[y1:y2, x1:x2] > 0).any()


def test_grey_frames_get_a_grey_picture(picture):
    f = np.repeat(np.random.default_rng(2).integers(0, 255, (120, 120, 1), dtype=np.uint8), 3, 2)
    y = xa.average_face_mask(f, (40, 30, 50, 60), xa.ExtraSpec("avgface", 0, padding=0), picture)
    assert np.array_equal(y[..., 0], y[..., 2])


def test_keys():
    assert parse_key("avgface_p8").key == "avgface_p8"
    assert parse_key("solid_p0").padding == 0 and parse_key("solid").padding == 15
