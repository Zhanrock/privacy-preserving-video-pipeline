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


@pytest.mark.parametrize("method", ["avghead", "blackbox"])
@pytest.mark.parametrize("box", [(40, 30, 50, 60), (-5, 70, 40, 45), (90, 80, 40, 50)])
def test_wide_region_does_not_depend_on_the_person(tmp_path, method, box):
    g = np.random.default_rng(4)
    cv2.imwrite(str(tmp_path / "a_wide.png"), g.integers(1, 255, (300, 280, 3), dtype=np.uint8))
    spec = xa.ExtraSpec(method, 25, "relative", 0)
    a = g.integers(1, 255, (120, 120, 3), dtype=np.uint8)
    x, y, w, h = box
    m = round(w * 0.25)
    inside = np.zeros(a.shape[:2], bool)
    inside[max(0, y - m):y + h + m, max(0, x - m):x + w + m] = True
    b = a.copy()
    b[inside] = g.integers(1, 255, (inside.sum(), 3), dtype=np.uint8)
    ya, yb = (xa.region_mask(z, box, spec, str(tmp_path / "a.png")) for z in (a, b))
    assert np.array_equal(ya, yb) and np.array_equal(ya[~inside], a[~inside])
    assert parse_key(f"{method}_q25").key == f"{method}_q25"


def test_wide_average_puts_the_face_in_the_box(tmp_path):
    """Average of one synthetic face: the wide picture, cut to the box, is the narrow picture."""
    import make_average_face as maf

    im = cv2.GaussianBlur(np.random.default_rng(5).integers(0, 255, (250, 250, 3), dtype=np.uint8), (0, 0), 6)
    lm = np.array([[100, 110], [140, 110], [120, 130], [105, 150], [135, 150]], float)
    f = [(im, (80, 80, 80, 100), lm)]
    narrow, rel = maf.average(f)
    wide, _ = maf.average(f, xa.MARGIN)
    m = round(xa.MARGIN * maf.W)
    assert np.abs(wide[m:-m, m:-m].astype(int) - narrow).mean() < 3
    np.save(tmp_path / "a_landmarks.npy", rel)
    assert np.allclose(xa.box_landmarks((80, 80, 80, 100), str(tmp_path / "a.png")), lm, atol=0.01)
