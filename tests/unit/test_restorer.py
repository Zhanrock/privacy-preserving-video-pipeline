"""Unit tests for eval_restorer.py and analyze_29d.py (run 2026-12-29-d): synthetic images only."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

cv2 = pytest.importorskip("cv2")
pytest.importorskip("torch")
import analyze_29d as an  # noqa: E402
import eval_restorer as r  # noqa: E402


def test_untrained_network_is_the_identity():
    x = np.random.default_rng(0).integers(0, 256, (2, 112, 112, 3), dtype=np.uint8)
    assert np.array_equal(np.stack(r.restore(r.make_net().eval(), list(x))), x)


def test_training_undoes_a_brightness_shift():
    g = np.random.default_rng(0)
    y = np.stack([cv2.resize(g.integers(60, 200, (7, 7, 3), dtype=np.uint8), (112, 112)) for _ in range(16)])
    net, info = r.train(y - 40, y, epochs=12, batch=8, log=lambda s: None)
    assert info["epochs_run"] == 12 and np.abs(np.stack(r.restore(net, list(y - 40))).astype(int) - y).mean() < 20


def test_target_shares_the_crop_of_the_anonymized_face():
    class T:
        def _detect(self, im):
            f = im.shape[0] / 200
            b = tuple(int(v * f) for v in (60, 50, 80, 100))
            return b, np.array([[80, 85], [120, 85], [100, 105], [85, 128], [115, 128]], np.float32) * f

        def anonymize(self, frame, box, spec):
            return frame

        def _align(self, frame, lmk):
            from privacy_pipeline.attacks.reid_eval import ReIDEvaluator
            return ReIDEvaluator._align(frame, lmk)

    full = cv2.resize(np.random.default_rng(1).integers(0, 256, (12, 12, 3), dtype=np.uint8), (200, 200))
    crop, target, _, found, lost, _ = r.pair(T(), full, 0.5, None, lambda a, b: 1.0)
    assert found and not lost and np.abs(crop.astype(int) - target).mean() < 8


def test_verdicts():
    assert "strengthens" in an.v_restore(0.05) and "little" in an.v_restore(0.0) and an.v_restore(0.03) == "no claim"
    assert "holds" in an.v_union(0.12) and an.v_union(0.21) == "defeated" and an.v_union(0.15) == "no claim"
    assert "not hide" in an.v_video(0.21, 0.9) and "useful" in an.v_video(0.1, 0.5) and an.v_video(0.1, 0.2) == "no claim"


def test_verdict_29e():
    import analyze_29e as e
    assert e.verdict([0.13, 0.5]).startswith("no setting") and "survives" in e.verdict([0.09, 0.5]) and e.verdict([0.11, 0.5]) == "no claim"


def test_job_options_and_29f_verdicts():
    import analyze_29f as f
    s, o = r.parse_job("pixelate_r7_p8@j75@s2")
    assert s.key == "pixelate_r7_p8" and o == {"jpeg": 75, "seed": 2, "fold": False, "h264": 0, "fant": False, "box": False}
    assert r.parse_job("deface")[0].key.startswith("deface") and r.parse_job("gaussian_r70_p15@fold")[1]["fold"]
    assert f.lift(0.05, "a", "b") == "a" and f.lift(0.0, "a", "b") == "b" and f.lift(0.03, "a", "b") == "no claim"
    assert "makes a" in f.rescued([(0.6, 0.09), (0.7, 0.4)]) and "does not" in f.rescued([(0.6, 0.13), (0.3, 0.02)]) and f.rescued([(0.6, 0.11)]) == "no claim"


def test_h264_keeps_the_frame_in_place():
    pytest.importorskip("av")
    g = np.random.default_rng(3)
    im = cv2.GaussianBlur(g.integers(0, 255, (75, 81, 3), dtype=np.uint8), (0, 0), 4)
    y = r.h264(im, 18)
    d = [np.abs(np.roll(y, s, 1).astype(int) - im)[:, 5:-5].mean() for s in (-2, -1, 0, 1, 2)]
    assert y.shape == im.shape and int(np.argmin(d)) == 2
