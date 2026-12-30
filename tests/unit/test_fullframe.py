"""Reading ChokePoint's full frames, and the wide views (synthetic archives)."""
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import eval_fullframe as ff  # noqa: E402
import extra_anonymizers as xa  # noqa: E402


def add(t, name, data):
    m = tarfile.TarInfo(name)
    m.size = len(data)
    t.addfile(m, io.BytesIO(data))


def test_frames_eyes_and_window(tmp_path):
    img = lambda v, ext: cv2.imencode(ext, np.full((600, 800, 3) if ext == ".jpg" else (96, 96), v, np.uint8))[1].tobytes()   # noqa: E731
    with tarfile.open(tmp_path / "P1E.tar.xz", "w:xz") as t:
        for i in range(10, 21):
            add(t, f"P1E_S1_C1/0003/{i:08d}.pgm", img(i, ".pgm"))
    want = ff.wanted(tmp_path / "P1E.tar.xz")
    assert len(want) == 3 and all(k[0] == "P1E_S1_C1" and v == ["0003"] for k, v in want.items())
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode="w:xz") as u:
        for i in range(5, 25):
            add(u, f"P1E_S1_C1/{i:08d}.jpg", img(i * 10, ".jpg"))
    with tarfile.open(tmp_path / "P1E_S1.tar.xz", "w:xz") as t:
        add(t, "P1E_S1_C1.tar.xz", inner.getvalue())
    F = ff.frames([tmp_path / "P1E_S1.tar.xz"], want)
    assert set(F) == set(want) and all(abs(int(v[0, 0, 0]) - k[1] * 10) <= 2 for k, v in F.items())
    xml = '<!DOCTYPE GroundTruth>\n<dataset name="P1E_S1_C1">' + "".join(
        f'<frame number="{i:08d}"><person id="0003"><leftEye x="628" y="198"/><rightEye x="646" y="200"/></person></frame>' for i in range(30)) + "</dataset>"
    with tarfile.open(tmp_path / "groundtruth.tar.xz", "w:xz") as t:
        add(t, "groundtruth/P1E_S1_C1.xml", xml.encode())
    E = ff.eyes(tmp_path / "groundtruth.tar.xz", {"P1E_S1_C1"})
    assert E["P1E_S1_C1", 12, "0003"] == (637.0, 199.0)
    w, c = ff.window(np.zeros((600, 800, 3), np.uint8), (637.0, 199.0))
    assert w.shape[:2] == (400, 400) and c == (237.0, 199.0)


def test_view_is_centred_and_scaled():
    im = np.zeros((200, 200, 3), np.uint8)
    im[90:110, 90:110] = 255
    v = xa.view(im, (80, 80, 40, 40), 2, 80)
    assert v.shape == (80, 80, 3) and v[40, 40, 0] == 255 and abs((v > 128).mean() - 20 * 20 / 80 ** 2) < 0.01
    assert xa.view(im, (0, 0, 40, 40), 3, 50).shape == (50, 50, 3) and xa.view(im, (0, 0, 40, 40), 0, 50).shape == (50, 50, 3)


def test_background_only_removes_the_column():
    im = np.full((120, 120, 3), 9, np.uint8)
    y = xa.region_mask(im, (40, 30, 40, 40), xa.ExtraSpec("bgonly", 60, "relative", 0))
    assert (y[6:, 16:104] == 0).all() and (y[:, :16] == 9).all() and (y[:6] == 9).all()
