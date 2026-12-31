"""Track matching across sequences, and the static check of old checkpoints."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import eval_person_reid as pr  # noqa: E402
import third_party as tp  # noqa: E402


def test_rank1_never_uses_the_same_session():
    e = np.eye(3)
    z = np.stack([e[0], e[0], e[1], e[2]])
    person, ses, cam = np.array(["a", "b", "a", "b"]), np.array(["S1", "S1", "S2", "S2"]), np.array(["C1", "C1", "C1", "C2"])
    g = np.stack([e[0], e[0], e[0], e[1]])
    hit, ok = pr.rank1(z, g, person, ses, cam)
    assert ok.all() and hit[0] and not hit[1]
    hit, ok = pr.rank1(z, g, person, ses, cam, far=True)
    assert ok.tolist() == [False, True, False, True] and hit[1]


def test_static_check_sees_code(tmp_path):
    class Bad:
        def __reduce__(self):
            return (print, ("x",))

    f = tmp_path / "x.pth"
    f.write_bytes(b"".join(pickle.dumps(o, 2) for o in (1, 1001, {}, Bad(), [])))
    assert {("__builtin__", "print")} == tp.named_globals(f) - tp.TENSOR_GLOBALS
