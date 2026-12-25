"""Unit tests for eval_finetuned_attacker.py (run 2026-12-25-b): random weights and synthetic crops only."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
fp = pytest.importorskip("facenet_pytorch")
import eval_finetuned_attacker as ft  # noqa: E402


def net():
    torch.manual_seed(0)
    return fp.InceptionResnetV1(pretrained=None, classify=False).eval()


def test_parse_key():
    s = ft.parse_key("pixelate_r7_p8")
    assert (s.method, s.strength, s.mode, s.padding) == ("pixelate", 7.0, "relative", 8)
    assert s.key == "pixelate_r7_p8"
    assert ft.parse_key("gaussian_r70_p15").key == "gaussian_r70_p15"
    assert ft.parse_key("clear").method == "clear"
    with pytest.raises(ValueError):
        ft.parse_key("blur_7")


def test_split_matches_full_forward():
    n = net()
    sp = ft.Split(n, "repeat_2")
    x = torch.randn(3, 3, 160, 160)
    with torch.no_grad():
        full = n(x)
        mine = sp.top(sp.frozen(x))
    assert torch.allclose(full, mine, atol=1e-5)
    assert all(not p.requires_grad for p in n.conv2d_1a.parameters())
    assert all(p.requires_grad for p in n.repeat_2.parameters())
    assert 0.5 < sp.share() < 1.0


def test_stem_feats_shape_and_flip():
    sp = ft.Split(net(), "repeat_2")
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(5)]
    f = sp and ft.stem_feats(sp, crops, batch=2)
    assert f.shape[:2] == (5, 2) and f.dtype == np.float16
    sym = np.concatenate([crops[0][:, :56], crops[0][:, :56][:, ::-1]], 1)   # mirror-symmetric crop
    g = ft.stem_feats(sp, [sym])
    assert np.allclose(g[0, 0], g[0, 1][..., ::-1], atol=0.05)


def test_finetune_learns_identities_and_stops_on_time():
    sp = ft.Split(net(), "mixed_7a")
    rng = np.random.default_rng(1)
    K, per = 6, 4
    shape = ft.stem_feats(sp, [np.zeros((112, 112, 3), np.uint8)]).shape[2:]
    centres = rng.normal(0, 1, (K, *shape))
    X = np.stack([np.stack([centres[i] + 0.3 * rng.normal(0, 1, shape)] * 2) for i in range(K) for _ in range(per)]).astype(np.float16)
    y = np.repeat(np.arange(K), per)
    info = ft.finetune(sp, X, y, epochs=6, batch=8, lr=1e-3, log=lambda s: None)
    assert info["epochs_run"] == 6 and info["loss"][-1] < info["loss"][0]
    e = ft.embed_top(sp, X[:, 0])
    acc = ((e @ e.T - 2 * np.eye(len(y))).argmax(1) // per == y).mean()
    assert acc > 0.8
    info = ft.finetune(sp, X, y, epochs=50, batch=8, time_left=0.0, log=lambda s: None)
    assert info["epochs_run"] == 1


def test_ft_hits_folds():
    rng = np.random.default_rng(2)
    P = 10
    people = np.arange(P)
    ec = ft._unit(rng.normal(0, 1, (P, 512)))
    ec = np.stack([ec, ec])
    ea = ec.copy()
    ea[:, 5:] = ft._unit(rng.normal(0, 1, (2, 5, 512)))                 # people 5-9 anonymized beyond recognition
    test = np.zeros(P, bool)
    test[::2] = True
    h = ft.ft_hits(ea, ec, people, test)
    assert set(h) == {"ft_clear", "ft_matched", "ft_both"} and h["ft_clear"].shape == (2, 5)
    assert h["ft_clear"][:, :3].all()                                   # people 0, 2, 4 recognised
    assert h["ft_both"][:, :3].all()
