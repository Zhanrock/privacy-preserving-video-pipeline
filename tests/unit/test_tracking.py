"""The tracker and its measures on made-up boxes."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import eval_tracking as tr  # noqa: E402


def walk(ts, x0, v, y=50):
    return {t: (x0 + v * t, y, 20, 24) for t in ts}


def run(paths):
    ts = range(40)
    return tr.track([(t, [p[t] for p in paths if t in p]) for t in ts])


def test_two_people_and_a_gap():
    a, b = walk(range(40), 0, 10), walk([t for t in range(40) if not 15 <= t < 20], 500, -8, 150)
    k = run([a, b])
    truth = {(t, i): (p[t][0] + 10, p[t][1] + 12) for i, p in enumerate((a, b)) for t in p}
    m = tr.measure(k, truth)
    assert m == {"people": 2, "tracks": 2, "person_frames": 75, "covered": 75, "one_track": 2}


def test_long_gap_splits_and_short_tracks_do_not_count():
    a = walk([t for t in range(40) if t < 10 or t >= 25], 0, 5)
    m = tr.measure(run([a, walk(range(3), 300, 0)]), {(t, 0): (5 * t + 10, 62) for t in range(40)})
    assert m["tracks"] == 2 and m["one_track"] == 0 and m["covered"] == 25


def test_nothing_found():
    assert tr.measure(run([]), {(t, 0): (1, 1) for t in range(9)}) == {"people": 1, "tracks": 0, "person_frames": 9, "covered": 0, "one_track": 0}
