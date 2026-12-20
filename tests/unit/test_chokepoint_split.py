"""2026-12-20-b: random candidate settings for split-half tuning on ChokePoint."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_extra_settings_distinct_deterministic_and_skip_known():
    from eval_chokepoint import extra_settings

    a = extra_settings(20, 2020, set())
    b = extra_settings(20, 2020, set())
    assert [s.key for s, _ in a] == [s.key for s, _ in b]
    assert len({s.key for s, _ in a}) == 20
    known = {a[0][0].key, a[1][0].key}
    c = extra_settings(20, 2020, known)
    assert not known & {s.key for s, _ in c}
    assert all(m[0]["run"] == "random_candidates" for _, m in c)


def test_extra_settings_zero():
    from eval_chokepoint import extra_settings

    assert extra_settings(0, 1, set()) == []
