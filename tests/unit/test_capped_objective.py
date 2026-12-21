"""Unit tests for the capped objective of search_baselines.py (2026-12-21-a)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

sb = pytest.importorskip("search_baselines")


def m(p, u, e2e):
    return {"privacy_score": p, "utility_score": u, "reid": {"end_to_end_reid": e2e}}


def test_pxu_default():
    assert sb.objective(m(0.8, 0.9, 0.3), "pxu") == pytest.approx(0.72)


def test_capped_feasible_is_utility():
    assert sb.objective(m(0.1, 0.9, 0.08), "capped", 0.10) == pytest.approx(0.9)
    assert sb.objective(m(0.1, 0.9, 0.10), "capped", 0.10) == pytest.approx(0.9)


def test_capped_infeasible_below_every_feasible():
    bad = sb.objective(m(0.9, 1.0, 0.12), "capped", 0.10)
    worse = sb.objective(m(0.9, 1.0, 0.40), "capped", 0.10)
    assert bad < 0 <= sb.objective(m(0.0, 0.0, 0.0), "capped", 0.10)
    assert worse < bad


def test_global_setting_used_by_searches():
    sb.OBJECTIVE.update(name="capped", cap=0.2)
    try:
        assert sb.objective(m(0.5, 0.7, 0.15)) == pytest.approx(0.7)
    finally:
        sb.OBJECTIVE.update(name="pxu", cap=None)


def test_bisect_maximizes_capped_value():
    # feasible only for strength >= 8; utility falls with strength: bisect must end near 8
    sb.OBJECTIVE.update(name="capped", cap=0.10)
    seen = {}
    try:
        def evaluate(p):
            s = p["strength"]
            v = sb.objective(m(0.5, 1 - s / 20, 0.05 if s >= 8 else 0.3))
            seen[s] = v
            return v
        sb.bisect_family("pixelate_relative", 5, evaluate)
    finally:
        sb.OBJECTIVE.update(name="pxu", cap=None)
    best = max(seen, key=seen.get)
    assert seen[best] > 0 and best >= 8
