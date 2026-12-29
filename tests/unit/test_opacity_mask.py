"""Unit tests for the semi-transparent mask and analyze_29b.py (run 2026-12-29-b): synthetic images only."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze_29b as an  # noqa: E402
import extra_anonymizers as xa  # noqa: E402

pytest.importorskip("cv2")
BOX = (50, 30, 48, 56)


def img():
    return np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)


def test_blend_darkens_the_padded_region_only():
    f, s = img(), xa.ExtraSpec("opacity", 90, "relative", 8)
    out = xa.anonymize(f, BOX, s)
    assert np.array_equal(out[22:94, 42:106], np.round(f[22:94, 42:106] * (1 - 90 / 100)).astype(np.uint8))
    m = np.ones(f.shape[:2], bool)
    m[22:94, 42:106] = False
    assert np.array_equal(out[m], f[m])


@pytest.mark.parametrize("o", [80, 90, 95, 98])
def test_inversion_recovers_the_face_up_to_rounding(o):
    f = img()
    rec = xa.anonymize(f, BOX, xa.ExtraSpec("opacity", o, "relative", 8, invert=True))
    assert np.abs(rec.astype(int) - f).max() <= 0.5 / (1 - o / 100) + 1


def test_grid_and_keys():
    keys = [s.key for s in xa.opacity_grid()]
    assert len(keys) == len(set(keys)) == 10 and {"opacity_90_p8", "opacity_90_p8_inv"} <= set(keys)


def test_verdicts():
    assert an.primary_opacity(0.12, 0.5).startswith("a 90 %")
    assert an.primary_opacity(0.21, 0.9).startswith("an attacker")
    assert an.primary_opacity(0.15, 0.9) == an.primary_opacity(0.05, 0.3) == "no claim"
    assert "holds" in an.primary_solid(0.05) and "not hold" in an.primary_solid(0.11) and an.primary_solid(0.07) == "no claim"


def test_jpeg_variant_compresses_then_inverts():
    f = img()
    a = xa.anonymize(f, BOX, xa.ExtraSpec("opacity", 90, "relative", 8, jpeg=75))
    b = xa.anonymize(f, BOX, xa.ExtraSpec("opacity", 90, "relative", 8, jpeg=75, invert=True))
    assert a.shape == f.shape and not np.array_equal(a, xa.anonymize(f, BOX, xa.ExtraSpec("opacity", 90, "relative", 8)))
    x, y, w, h = BOX
    assert b[y:y + h, x:x + w].mean() > 5 * a[y:y + h, x:x + w].mean()
    keys = [s.key for s in xa.opacity_jpeg_grid()]
    assert len(set(keys)) == len(keys) == 14 and "opacity_90_p8_j75_inv" in keys


def test_verdicts_29c():
    import analyze_29c as c
    assert c.primary_coarse(0.12, 0.5).startswith("a useful") and c.primary_coarse(0.21, 0.9) == "defeated"
    assert c.primary_coarse(0.05, 0.4) == c.primary_coarse(0.15, 0.9) == "no claim"
    assert "does not protect" in c.primary_jpeg(0.21, 0.9) and "useful" in c.primary_jpeg(0.1, 0.6) and c.primary_jpeg(0.1, 0.3) == "no claim"
