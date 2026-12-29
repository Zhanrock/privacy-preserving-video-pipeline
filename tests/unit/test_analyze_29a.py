"""Verdict rules and file handling of analyze_29a.py (run 2026-12-29-a), on synthetic result files."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import analyze_29a as a  # noqa: E402


def pack(h):
    return np.packbits(np.asarray(h, bool)).tobytes().hex()


def test_primary_bars():
    assert a.primary(0.05).startswith("fine-tuning makes ArcFace stronger")
    assert a.primary(0.049) == "no qualitative claim"
    assert a.primary(0.011) == "no qualitative claim"
    assert a.primary(0.01) == "fine-tuning adds little over ArcFace's linear head"
    assert a.primary(-0.02, all_complete=False).startswith("no qualitative claim")
    assert a.primary(0.08, all_complete=False).startswith("fine-tuning makes")


def test_secondary_bars():
    assert a.secondary(0.12) == "the 29 px cap setting holds against a fine-tuned ArcFace"
    assert a.secondary(0.121) == "no qualitative claim"
    assert a.secondary(0.20) == "no qualitative claim"
    assert a.secondary(0.201) == "a fine-tuned ArcFace defeats the 29 px cap setting"


def write(root, run, method, base, scale, part, key, ft_rate, lda_rate, n=40, complete=True):
    rng = np.random.default_rng(part)
    folds = (np.arange(n) % 2).tolist()
    h = lambda r: [pack(rng.random(n) < r), pack(rng.random(n) < r)]
    x = {"method": method, "reid_scale": scale, "part": part, "setting": key, "n_people": n, "folds": folds,
         "utility": 0.5, "complete": complete, "onnx_max_diff": 1e-6,
         "train": [{"epochs_run": 15 if complete else 7}, {"epochs_run": 15}],
         base: {"trained": {"acc": lda_rate, "hits": [pack(np.arange(n) < lda_rate * n)] * 2}},
         "finetuned": {k: {"acc": ft_rate, "hits": h(ft_rate)} for k in ("ft_clear", "ft_matched", "ft_both")}}
    d = Path(root) / run
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{method}_x{scale:g}_r{part}.json").write_text(json.dumps(x))


def test_load_lift_and_main(tmp_path, capsys):
    for scale in (0.3, 1.0):
        for i, k in enumerate(a.KEYS):
            write(tmp_path, "2026-12-29-a", "finetuned_arcface", "frozen_arcface", scale, i, k,
                  0.9 if k.startswith("clear") else 0.5, 0.9 if k.startswith("clear") else 0.1)
            write(tmp_path, "2026-12-25-b", "finetuned_attacker", "frozen_facenet", scale, i, k, 0.3, 0.05)
    (tmp_path / "2026-12-29-a" / "finetuned_arcface_x1_r9.json").write_text(json.dumps({"part": 9, "results": []}))
    R = a.load(str(tmp_path))
    assert len(R) == 12 and R[(0.3, "pixelate_r7_p8")]["a_lda"] == 0.1
    li, m, complete = a.lift(R, 0.3)
    assert m == 5 and complete and 0.25 < li < 0.55
    a.main(str(tmp_path))
    out = capsys.readouterr().out
    assert out.count("PRIMARY") == 2 and "lower bounds" in out and "SECONDARY" in out
    assert "either fine-tuned attacker" in out and "fold 1: mean lift" in out
