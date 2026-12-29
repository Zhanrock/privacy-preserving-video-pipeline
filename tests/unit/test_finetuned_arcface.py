"""Unit tests for eval_finetuned_arcface.py (run 2026-12-29-a): a small random residual network exported to ONNX
stands in for ArcFace (same op types: Conv, PRelu, BatchNormalization, Add, Flatten, Gemm); synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("onnx2torch")
pytest.importorskip("onnxruntime")
import eval_finetuned_arcface as fa  # noqa: E402
import eval_finetuned_attacker as ft  # noqa: E402

nn = torch.nn


class Block(nn.Module):
    def __init__(self, c, stride=1):
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.prelu, self.conv2 = nn.PReLU(c), nn.Conv2d(c, c, 3, stride, 1, bias=False)
        self.down = nn.Conv2d(c, c, 1, stride, bias=False) if stride > 1 else None

    def forward(self, x):
        y = self.conv2(self.prelu(self.conv1(self.bn1(x))))
        return y + (self.down(x) if self.down is not None else x)


class Tiny(nn.Module):
    """3 residual blocks on 112 x 112 input, 32-d embedding."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, 4, 1, bias=False), nn.PReLU(8))
        self.blocks = nn.Sequential(Block(8, 2), Block(8), Block(8, 2))
        self.bn2, self.fc, self.features = nn.BatchNorm2d(8), nn.Linear(8 * 7 * 7, 32), nn.BatchNorm1d(32)

    def forward(self, x):
        x = self.bn2(self.blocks(self.stem(x)))
        return self.features(self.fc(torch.flatten(x, 1)))


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory):
    torch.manual_seed(0)
    m = Tiny()
    for b in m.modules():                                   # non-trivial running stats
        if isinstance(b, (nn.BatchNorm2d, nn.BatchNorm1d)):
            b.running_mean.uniform_(-0.2, 0.2)
            b.running_var.uniform_(0.5, 1.5)
    m.eval()
    with torch.no_grad():
        m.fc.weight[0, 0] = 1e-40                           # a float32 denormal, as in the real file
    p = tmp_path_factory.mktemp("onnx") / "tiny.onnx"
    torch.onnx.export(m, torch.randn(1, 3, 112, 112), str(p), input_names=["data"], output_names=["emb"],
                      opset_version=13, dynamo=False)
    return p


def crops(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(n)]


def test_load_zeroes_denormals_and_matches_onnxruntime(onnx_path):
    gm, n = fa.load_arcface_torch(onnx_path)
    assert n >= 1
    sp = fa.ArcSplit(gm, cut_add=2)
    assert fa.check_against_onnx(sp, onnx_path, crops(4)) < 1e-4


def test_split_matches_full_forward_and_freezes_stem(onnx_path):
    gm, _ = fa.load_arcface_torch(onnx_path)
    sp = fa.ArcSplit(gm, cut_add=2)
    x = torch.randn(3, 3, 112, 112)
    with torch.no_grad():
        full = torch.nn.functional.normalize(gm(x), dim=1)
        mine = sp.top(sp.frozen(x))
    assert torch.allclose(full, mine, atol=1e-5)
    assert all(not p.requires_grad for p in sp.f0.parameters())
    assert all(p.requires_grad for p in sp.trainable())
    assert not set(map(id, sp.f0.parameters())) & set(map(id, sp.f1.parameters()))
    assert 0.0 < sp.share() < 1.0
    with pytest.raises(ValueError):
        fa.ArcSplit(gm, cut_add=9)


def test_set_train_touches_only_the_top(onnx_path):
    gm, _ = fa.load_arcface_torch(onnx_path)
    sp = fa.ArcSplit(gm, cut_add=2)
    bn = (nn.BatchNorm1d, nn.BatchNorm2d)
    top = [m for m in sp.f1.modules() if isinstance(m, bn)]
    stem = [m for m in sp.f0.modules() if isinstance(m, bn)]
    assert top and stem and not set(map(id, top)) & set(map(id, stem))
    sp.set_train(True)
    assert all(m.training for m in top) and not any(m.training for m in stem)
    sp.set_train(False)
    assert not any(m.training for m in top)


def test_stem_feats_with_arcface_preprocessing(onnx_path):
    import recognizers as rec

    gm, _ = fa.load_arcface_torch(onnx_path)
    sp = fa.ArcSplit(gm, cut_add=2)
    f = ft.stem_feats(sp, crops(5), batch=2, pre=rec.pre_arcface)
    assert f.shape[:2] == (5, 2) and f.dtype == np.float16
    e = ft.embed_top(sp, f[:, 0])
    x = torch.from_numpy(np.stack([rec.pre_arcface(c) for c in crops(5)]))
    with torch.no_grad():
        ref = torch.nn.functional.normalize(gm(x), dim=1).numpy()
    assert np.abs(e - ref).max() < 1e-2                      # float16 cache


def test_finetune_learns_identities_and_restores(onnx_path):
    gm, _ = fa.load_arcface_torch(onnx_path)
    sp = fa.ArcSplit(gm, cut_add=1)
    init = {k: v.clone() for k, v in gm.state_dict().items()}
    rng = np.random.default_rng(1)
    K, per = 6, 4
    shape = ft.stem_feats(sp, crops(1), pre=lambda c: np.zeros((3, 112, 112), np.float32)).shape[2:]
    centres = rng.normal(0, 1, (K, *shape))
    X = np.stack([np.stack([centres[i] + 0.3 * rng.normal(0, 1, shape)] * 2) for i in range(K) for _ in range(per)]).astype(np.float16)
    y = np.repeat(np.arange(K), per)
    # ft.finetune draws a 512-d CosFace head; the tiny network embeds in 32-d, so widen its output for the test
    info = ft.finetune(_Wide(sp), X, y, epochs=8, batch=8, lr=1e-3, log=lambda s: None)
    assert info["epochs_run"] == 8 and info["loss"][-1] < info["loss"][0]
    assert not any(m.training for m in sp.f1.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)))
    gm.load_state_dict(init)
    assert all(torch.equal(v, init[k]) for k, v in gm.state_dict().items())


class _Wide:
    """Pads the 32-d embedding with zeros to 512-d so ft.finetune's 512-d head fits (test only)."""

    def __init__(self, sp):
        self.sp, self.torch, self.net = sp, sp.torch, sp.net

    def top(self, z):
        e = self.sp.top(z)
        return self.torch.nn.functional.pad(e, (0, 512 - e.shape[1]))

    def trainable(self):
        return self.sp.trainable()

    def set_train(self, on):
        self.sp.set_train(on)
