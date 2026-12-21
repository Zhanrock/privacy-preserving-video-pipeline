"""Unit tests for the strength grid of run 2026-12-21-b and its analysis (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import analyze_21b as an  # noqa: E402


def test_grid_is_complete_and_unique():
    ev = pytest.importorskip("eval_scaled")
    keys = [s.key for s, _ in ev.strength_grid()]
    assert keys[0] == "clear_a0_p15"
    assert len(keys) == len(set(keys)) == 2 + 3 * (15 + 9)
    assert "gaussian_r70_p15" in keys and "pixelate_r7_p8" in keys


def fake(n=1000):
    rng = np.random.default_rng(1)
    return {k: {"a": (rng.random(n) < a).astype(float), "det": (rng.random(n) < u).astype(float)}
            for k, (a, u) in {"weak": (0.5, 0.95), "good": (0.06, 0.7), "strong": (0.02, 0.05)}.items()}


def test_split_half_takes_the_most_useful_feasible_setting():
    S = fake()
    rows = an.split_half(S, list(S), 1000, 0.10, lambda a: a)
    assert {r[2] for r in rows} == {"good"}
    u, a, _ = an.line(rows)
    assert abs(u - 0.7) < 0.04 and abs(a - 0.06) < 0.02
    assert an.verdict(u, a).startswith("a useful")


def test_infeasible_split_counts_as_zero_utility():
    S = {"weak": fake()["weak"]}
    u, a, _ = an.line(an.split_half(S, ["weak"], 1000, 0.10, lambda a: a))
    assert u == 0 and np.isnan(a)
    assert an.verdict(u, a).startswith("no setting")
