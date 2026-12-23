"""Unit tests for the analysis of run 2026-12-23-a (strength grid scored by other attackers; synthetic data only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import analyze_23a as an  # noqa: E402

N = 1000


def setting(rng, u, **rates):
    d = {"method": "pixelate", "det": (rng.random(N) < u).astype(float)}
    d |= {r: rng.random((2, N)) < p for r, p in rates.items()}
    return d


def fake():
    rng = np.random.default_rng(3)
    return {"weak": setting(rng, 0.95, arcface=0.5, facenet=0.5),
            "good_for_arc": setting(rng, 0.8, arcface=0.06, facenet=0.3),
            "good_for_both": setting(rng, 0.6, arcface=0.05, facenet=0.07),
            "strong": setting(rng, 0.05, arcface=0.01, facenet=0.01)}


def test_choice_depends_on_the_attacker():
    S = fake()
    rows = an.split_half(S, list(S), N, 0.10, "facenet", "facenet")
    assert {r[2] for r in rows} == {"good_for_both"}
    u, a, _ = an.summary(rows)
    assert abs(u - 0.6) < 0.05 and a < 0.10
    assert an.verdict_primary(u, a).startswith("the 29 px result holds")


def test_transfer_scores_the_arcface_choice_with_facenet():
    S = fake()
    rows = an.split_half(S, list(S), N, 0.10, "arcface", "facenet")
    assert {r[2] for r in rows} == {"good_for_arc"}
    _, a, _ = an.summary(rows)
    assert abs(a - 0.3) < 0.04
    assert an.verdict_transfer(a).startswith("the ArcFace-tuned setting does not hold")


def test_union_attacker_is_at_least_each_attacker():
    S = fake()
    for k in S:
        assert an.acc(S, k, ("arcface", "facenet")).mean() >= max(an.acc(S, k, "arcface").mean(), an.acc(S, k, "facenet").mean())


def test_infeasible_is_zero_utility_and_verdicts():
    S = {"weak": fake()["weak"]}
    u, a, _ = an.summary(an.split_half(S, ["weak"], N, 0.10, "facenet", "facenet"))
    assert u == 0 and np.isnan(a)
    assert an.verdict_primary(u, a).startswith("against FaceNet no setting")
    assert an.verdict_primary(0.4, 0.05) == "no qualitative claim"
    assert an.verdict_transfer(0.15) == "no qualitative claim"


def test_merge_rejects_different_detection():
    rng = np.random.default_rng(0)
    base = {"x": setting(rng, 0.5, arcface=0.1)}
    other = {"x": setting(rng, 0.9, facenet=0.1)}
    with pytest.raises(AssertionError):
        an.merge(base, other)
