"""Unit tests for extra_anonymizers.py and analyze_26a.py (run 2026-12-26-a): synthetic images only."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze_26a as an  # noqa: E402
import extra_anonymizers as xa  # noqa: E402

pytest.importorskip("cv2")


def img(seed=0, h=120, w=160):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


BOX = (50, 30, 48, 56)


def test_laplace_scale_matches_fan_defaults():
    assert xa.laplace_scale(16, 16, 0.5) == pytest.approx(255 * 16 / (256 * 0.5))


def test_dppix_without_noise_is_cell_means_and_leaves_outside_alone():
    f = img()
    s = xa.ExtraSpec("dppix", 8, "absolute", 0, 1, 1e12)
    out = xa.dppix(f, BOX, s)
    x, y, w, h = BOX
    roi = out[y:y + h, x:x + w].astype(int)
    ref = f[y:y + h, x:x + w].astype(float)
    assert np.all(np.abs(roi[:8, :8] - np.round(ref[:8, :8].reshape(-1, 3).mean(0))) <= 1)
    assert np.all(roi[:8, :8] == roi[0, 0])
    mask = np.ones(f.shape[:2], bool)
    mask[y:y + h, x:x + w] = False
    assert np.array_equal(out[mask], f[mask])


def test_dppix_is_repeatable_and_noisy():
    f = img(1)
    s = xa.ExtraSpec("dppix", 16, "absolute", 8, 16, 0.5)
    a, b = xa.dppix(f, BOX, s), xa.dppix(f, BOX, s)
    assert np.array_equal(a, b)
    clean = xa.dppix(f, BOX, xa.ExtraSpec("dppix", 16, "absolute", 8, 16, 1e12))
    assert np.abs(a.astype(int) - clean).mean() > 5


def test_dppix_relative_cells_follow_face_width():
    f = img(2)
    out = xa.dppix(f, BOX, xa.ExtraSpec("dppix", 6, "relative", 0, 1, 1e12))   # 48 px / 6 = 8 px cells
    x, y = BOX[:2]
    assert np.all(out[y:y + 8, x:x + 8] == out[y, x]) and not np.all(out[y:y + 8, x:x + 9] == out[y, x])


def test_deface_scale_bb_grows_each_edge_by_mask_scale_minus_one():
    assert list(xa.scale_bb(10, 10, 20, 30, 1.3)) == [7, 4, 23, 36]


def test_deface_blur_stays_in_grown_box_and_ellipse_keeps_corners():
    f = img(3)
    e = xa.deface_filter(f, BOX, xa.ExtraSpec("deface_blur", mask_scale=1.3, ellipse=True))
    b = xa.deface_filter(f, BOX, xa.ExtraSpec("deface_blur", mask_scale=1.3, ellipse=False))
    x1, y1, x2, y2 = xa.scale_bb(BOX[0], BOX[1], BOX[0] + BOX[2], BOX[1] + BOX[3], 1.3)
    mask = np.ones(f.shape[:2], bool)
    mask[max(0, y1):y2, max(0, x1):x2] = False
    assert np.array_equal(e[mask], f[mask]) and np.array_equal(b[mask], f[mask])
    assert np.array_equal(e[max(0, y1), max(0, x1)], f[max(0, y1), max(0, x1)])     # ellipse corner untouched
    assert not np.array_equal(b[max(0, y1), max(0, x1)], f[max(0, y1), max(0, x1)])
    cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
    assert np.array_equal(e[cy, cx], b[cy, cx])


def test_deface_mosaic_cells_are_constant():
    f = img(4)
    out = xa.deface_filter(f, BOX, xa.ExtraSpec("deface_mosaic", 20, mask_scale=1.3))
    x1, y1, _, _ = xa.scale_bb(BOX[0], BOX[1], BOX[0] + BOX[2], BOX[1] + BOX[3], 1.3)
    x1, y1 = max(0, x1), max(0, y1)
    assert np.all(out[y1:y1 + 20, x1:x1 + 20] == f[y1, x1])


def test_grid_keys_are_unique_and_include_registered_settings():
    keys = [s.key for s in xa.extra_grid()]
    assert len(keys) == len(set(keys)) and keys[0].startswith("clear")
    assert an.FAN in keys and an.DEFACE in keys


def test_verdict_rules():
    assert an.primary_dppix(0.05, 0.6).startswith("DP-Pix at its published defaults is useful")
    assert an.primary_dppix(0.05, 0.1).endswith("removes detectability at this size")
    assert an.primary_dppix(0.15, 0.6) == "no qualitative claim"
    assert an.primary_deface(0.25).startswith("the deface tool's default blur leaves")
    assert an.primary_deface(0.10).endswith("stays under the cap at this size")
    assert an.primary_deface(0.15) == "no qualitative claim"
