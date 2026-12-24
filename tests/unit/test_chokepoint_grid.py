"""Unit tests for the analysis of run 2026-12-24-a (strength grid on ChokePoint; synthetic data only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import analyze_24a as an  # noqa: E402

N, PEOPLE = 3000, 30


def setting(rng, u, **rates):
    d = {"det": (rng.random(N) < u).astype(float)}
    d |= {r: rng.random((2, N)) < p for r, p in rates.items()}
    d["union"] = np.any([d[r] for r in rates], 0)
    return d


def fake():
    rng = np.random.default_rng(5)
    return {"weak": setting(rng, 0.95, arcface=0.5, facenet=0.4),
            "ok": setting(rng, 0.7, arcface=0.06, facenet=0.03),
            "strong": setting(rng, 0.1, arcface=0.01, facenet=0.01)}


WHO = np.arange(N) % PEOPLE


def test_split_half_picks_most_useful_feasible_setting():
    S = fake()
    u, a, ch = an.summary(an.split_half(S, list(S), WHO, 0.10, "arcface", "arcface", splits=20))
    assert set(ch) == {"ok"}
    assert abs(u - 0.7) < 0.05 and a < 0.10
    assert an.verdict_secondary(u, a).startswith("on video a useful")


def test_union_is_stricter():
    S = fake()
    u, a, ch = an.summary(an.split_half(S, list(S), WHO, 0.05, "union", "union", splits=20))
    assert set(ch) == {"strong"}
    assert an.verdict_secondary(u, a).startswith("on video no")


def test_infeasible_counts_as_zero():
    S = {"weak": fake()["weak"]}
    u, a, ch = an.summary(an.split_half(S, list(S), WHO, 0.10, "arcface", "arcface", splits=5))
    assert u == 0.0 and np.isnan(a) and set(ch) == {None}


def test_primary_rule():
    assert an.verdict_primary(0.8, 0.07).startswith("the LFW-chosen cap setting carries")
    assert an.verdict_primary(0.8, 0.25).startswith("the LFW-chosen cap setting does not")
    assert an.verdict_primary(0.4, 0.07) == "no qualitative claim"
    assert an.verdict_primary(0.8, 0.15) == "no qualitative claim"
