"""Person-level utility (mock review 1, M4; 2026-12-19): matching and YOLOX decoding."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import eval_person_utility as pu  # noqa: E402


def test_iou():
    assert pu.iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert pu.iou_xyxy([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert abs(pu.iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-9


def test_agreement_one_to_one():
    ref = [[0, 0, 10, 10], [20, 20, 30, 30]]
    assert pu.agreement(ref, ref) == 2
    assert pu.agreement(ref, [[0, 0, 10, 10]]) == 1
    assert pu.agreement(ref, [[0, 0, 10, 10], [1, 1, 10, 10]]) == 1   # one test box per reference box
    assert pu.agreement(ref, []) == 0
    assert pu.agreement([], ref) == 0


def test_grid_layout():
    assert pu.GRIDS.shape == (8400, 2) and pu.STRIDES.shape == (8400, 1)
    assert tuple(pu.GRIDS[0]) == (0, 0) and tuple(pu.GRIDS[1]) == (1, 0)     # x runs fastest
    assert pu.STRIDES[6399, 0] == 8 and pu.STRIDES[6400, 0] == 16


def test_decode_one_person():
    raw = np.full((8400, 85), -10.0, np.float32)
    raw[:, 4:] = 0.0
    i = 6400 + 10 * 40 + 20                       # stride 16, cell x=20, y=10
    raw[i, :2] = 0.5                              # centre (20.5*16, 10.5*16) = (328, 168)
    raw[i, 2:4] = np.log(4.0)                     # 64 x 64
    raw[i, 4] = 0.9
    raw[i, 5] = 0.9                               # person
    raw[i + 1, 4], raw[i + 1, 6] = 0.9, 0.9       # a confident bicycle is ignored
    b = pu.yolox_decode(raw, ratio=0.5)
    assert len(b) == 1
    assert np.allclose(b[0], [(328 - 32) / 0.5, (168 - 32) / 0.5, (328 + 32) / 0.5, (168 + 32) / 0.5])


def test_decode_nms():
    raw = np.zeros((8400, 85), np.float32)
    raw[:, 2:4] = np.log(4.0)
    raw[0, 4] = raw[0, 5] = 0.95
    raw[1, 4] = raw[1, 5] = 0.9                   # neighbour cell, heavy overlap -> suppressed
    assert len(pu.yolox_decode(raw, 1.0)) == 1


def test_hog_runs():
    im = np.full((480, 640, 3), 127, np.uint8)
    assert pu.Hog()(im) == []


def test_matched_indices():
    ref = [[0, 0, 10, 10], [20, 20, 30, 30]]
    assert pu.matched(ref, [[20, 20, 30, 30]]) == {1}
    assert pu.matched(ref, [[0, 0, 10, 12]], 0.5) == {0}
    assert pu.matched(ref, [[0, 0, 10, 25]], 0.5) == set()
    assert pu.matched(ref, [[0, 0, 10, 25]], 0.3) == {0}           # IoU 0.4


def test_face_bin():
    person = [0, 0, 100, 200]
    assert pu.face_bin(person, []) == "none"
    assert pu.face_bin(person, [(150, 10, 30, 30)]) == "none"       # centre outside the person box
    assert pu.face_bin(person, [(40, 10, 10, 10)]) == "small"
    assert pu.face_bin(person, [(40, 10, 20, 20)]) == "mid"
    assert pu.face_bin(person, [(40, 10, 10, 10), (30, 5, 40, 40)]) == "large"   # widest face decides


def test_face_spec_padding_override():
    """2026-12-25-a: padding override per face."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec
    s = AnonSpec("gaussian", 70, "relative", 15)
    assert pu.face_spec(s, (0, 0, 40, 40), "own") is s
    z = pu.face_spec(s, (0, 0, 40, 40), "0")
    assert (z.method, z.strength, z.mode, z.padding) == ("gaussian", 70, "relative", 0)
    assert pu.face_spec(s, (0, 0, 40, 40), "rel0.15").padding == 6
    assert pu.face_spec(s, (0, 0, 10, 10), "rel0.15").padding == 2
    try:
        pu.face_spec(s, (0, 0, 10, 10), "bad")
        assert False
    except ValueError:
        pass


def test_anon_faces_min_size():
    b = [(0, 0, 8, 8), (0, 0, 19, 30), (0, 0, 20, 20), (0, 0, 50, 60)]
    assert pu.anon_faces(b, 8) == b
    assert pu.anon_faces(b, 20) == [(0, 0, 20, 20), (0, 0, 50, 60)]


def test_pad0_blurs_less_area():
    """Padding 0 changes only the face box; the setting's own padding changes pixels outside it."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec, ReIDEvaluator

    class T(ReIDEvaluator):
        def __init__(self):
            pass
    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    box = (80, 80, 40, 40)
    s = AnonSpec("solid", 0, "absolute", 15)
    a0 = T().anonymize(im.copy(), box, pu.face_spec(s, box, "0"))
    a15 = T().anonymize(im.copy(), box, s)
    out0 = (a0 != im).any(2)
    out0[80:120, 80:120] = False
    out15 = (a15 != im).any(2)
    out15[80:120, 80:120] = False
    assert not out0.any() and out15.any()
