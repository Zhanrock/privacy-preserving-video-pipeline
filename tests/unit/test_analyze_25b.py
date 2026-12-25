"""Unit tests for the pre-registered analysis of run 2026-12-25-b (verdict rules only; synthetic numbers)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import analyze_25b as an  # noqa: E402


def test_primary_rule():
    assert an.primary(0.12).startswith("the 29 px cap setting holds")
    assert an.primary(0.21).startswith("a fine-tuned attacker defeats")
    assert an.primary(0.15) == "no qualitative claim"


def test_secondary_rule():
    assert an.secondary(0.05).startswith("fine-tuning makes the attacker stronger")
    assert an.secondary(0.01).startswith("fine-tuning adds little")
    assert an.secondary(0.03) == "no qualitative claim"


def test_lift_ignores_clear_and_missing():
    R = {(0.3, k): {"a_ft": 0.2, "a_lda": 0.1} for k in an.KEYS[1:4]}
    R[(0.3, "clear_a0_p15")] = {"a_ft": 0.0, "a_lda": 0.9}
    li, m = an.lift(R, 0.3)
    assert m == 3 and abs(li - 0.1) < 1e-9
