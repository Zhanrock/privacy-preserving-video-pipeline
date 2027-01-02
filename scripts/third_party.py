"""
third_party.py -- published models, loaded from the authors' code and weights (fetch_third_party.sh; run 2026-12-31-a)
=====================================================================================================================
Only the files that define the networks are imported. Their other dependencies (basicsr, tops) are replaced by the few lines they need, so no
detector, trainer or downloader of these projects runs. Weights are read as tensors only, see load().

  person(name)     f(list of BGR images) -> unit rows; OSNet, 256 x 128, ImageNet normalization, as in torchreid's FeatureExtractor
  gfpgan()         f(list of 512 x 512 BGR faces aligned to the FFHQ template) -> restored faces, weight 0.5, as in inference_gfpgan.py
  dp2face(im, box) DeepPrivacy2's face anonymizer at its command-line default (truncation 0): the pixels inside the box are removed and
                   generated anew from a crop of 1.4 times the box
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("THIRD_PARTY", "/tmp/third_party"))
FFHQ = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)
COMMITS = {"osnet": "f8cd150f", "gfpgan": "7552a779", "dp2": "f4d8f09d"}


def sha(name):
    return hashlib.sha256((ROOT / "weights" / name).read_bytes()).hexdigest()


TENSOR_GLOBALS = {("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"), ("collections", "OrderedDict")} | {
    ("torch", t + "Storage") for t in ("Float", "Long", "Int", "Half", "Double", "Bool", "Byte")}


def named_globals(path):
    """What the pickles of an old-format checkpoint (before PyTorch 1.6) would import, read from the opcodes without executing them:
    magic number, protocol, system info, the object, the storage keys; raw tensor bytes follow."""
    import pickletools

    out = set()
    with open(path, "rb") as f:
        for _ in range(5):
            strings = []
            for op, arg, _pos in pickletools.genops(f):
                if op.name in ("GLOBAL", "INST"):
                    out.add(tuple(arg.split(" ", 1)))
                elif op.name == "STACK_GLOBAL":
                    out.add(tuple(strings[-2:]))
                elif op.name in ("EXT1", "EXT2", "EXT4"):
                    out.add(("extension", str(arg)))
                elif isinstance(arg, str):
                    strings.append(arg)
    return out


def load(name):
    """weights_only=True wherever the file format allows it. That mode refuses old-format files; those are read only if their pickles name
    nothing but tensor and dictionary constructors."""
    import zipfile

    import torch

    path = ROOT / "weights" / name
    if zipfile.is_zipfile(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    bad = named_globals(path) - TENSOR_GLOBALS
    if bad:
        raise RuntimeError(f"{name} names more than tensors, not loaded: {sorted(bad)}")
    return torch.load(path, map_location="cpu", weights_only=False)


def _stub(name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        n = ".".join(parts[:i])
        if n not in sys.modules:
            sys.modules[n] = types.ModuleType(n)
            sys.modules[n].__path__ = []
    for k, v in attrs.items():
        setattr(sys.modules[name], k, v)


def _module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


@functools.lru_cache(maxsize=None)
def network(name="osnet_ain"):

    m = _module("tp_" + name, ROOT / "osnet" / "torchreid" / "models" / f"{name}.py")
    sd = load(name + ".pth")
    sd = {k.removeprefix("module."): v for k, v in sd.get("state_dict", sd).items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    net = getattr(m, name + "_x1_0")(num_classes=1, pretrained=False)
    r = net.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys and all(k.startswith("classifier.") for k in r.missing_keys), r
    return net.eval()


@functools.lru_cache(maxsize=None)
def person(name="osnet_ain"):
    import torch

    net = network(name)
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def f(ims, batch=32):
        out = []
        with torch.no_grad():
            for i in range(0, len(ims), batch):
                x = [cv2.resize(c, (128, 256), interpolation=cv2.INTER_AREA if c.shape[0] > 256 else cv2.INTER_LINEAR) for c in ims[i:i + batch]]
                x = np.stack([((c[..., ::-1].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1) for c in x])
                out.append(net(torch.from_numpy(np.ascontiguousarray(x))).numpy())
        v = np.concatenate(out).astype(np.float64)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-10)

    return f


@functools.lru_cache(maxsize=None)
def gfpgan():
    import torch

    class Registry:
        def register(self):
            return lambda c: c

    _stub("basicsr.utils.registry", ARCH_REGISTRY=Registry())
    _stub("basicsr.archs.arch_util", default_init_weights=lambda *a, **k: None)      # every weight is loaded below
    _stub("tp_gfpgan")
    d = ROOT / "gfpgan" / "gfpgan" / "archs"
    _module("tp_gfpgan.stylegan2_clean_arch", d / "stylegan2_clean_arch.py")
    m = _module("tp_gfpgan.gfpganv1_clean_arch", d / "gfpganv1_clean_arch.py")
    net = m.GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None, fix_decoder=False, num_mlp=8,
                          input_is_latent=True, different_w=True, narrow=1, sft_half=True)
    net.load_state_dict(load("gfpgan.pth")["params_ema"], strict=True)
    net.eval()

    def f(faces, batch=4):
        out = []
        with torch.no_grad():
            for i in range(0, len(faces), batch):
                x = np.stack([(c[..., ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1) for c in faces[i:i + batch]])
                torch.manual_seed(0)                                              # the decoder draws noise
                y = net(torch.from_numpy(np.ascontiguousarray(x)), return_rgb=False, weight=0.5)[0].clamp(-1, 1).numpy()
                out += list(np.round((y.transpose(0, 2, 3, 1)[..., ::-1] + 1) * 127.5).astype(np.uint8))
        return out

    return f


@functools.lru_cache(maxsize=None)
def _dp2_stubs():
    import torch

    def assert_shape(t, ref):
        assert t.ndim == len(ref) and all(b is None or a == b for a, b in zip(t.shape, ref)), (t.shape, ref)

    _stub("tops", get_device=lambda: torch.device("cpu"), assert_shape=assert_shape, num_parameters=lambda m: sum(p.numel() for p in m.parameters()),
          to_cuda=lambda x: x)
    sys.path.insert(0, str(ROOT / "dp2"))


@functools.lru_cache(maxsize=None)
def _dp2():
    _dp2_stubs()
    from dp2.generator.stylegan_unet import StyleGANUnet

    # configs/generators/stylegan_unet.py with configs/fdf/stylegan.py and configs/datasets/fdf256.py
    net = StyleGANUnet(imsize=(256, 256), im_channels=3, min_fmap_resolution=8, cnum=64, max_cnum_mul=8, n_middle_blocks=0, z_channels=512,
                       mask_output=True, conv_clamp=256, input_cse=False, scale_grad=True, cse_nc=None, w_dim=512, n_keypoints=None,
                       input_keypoints=False, input_keypoint_indices=[], fix_errors=True)
    ck = load("dp2_fdf256.ckpt")
    sd = ck.get("EMA_generator", ck.get("running_average_generator"))
    own = net.state_dict()
    bad = [k for k, v in own.items() if k not in sd or sd[k].shape != v.shape]
    assert not bad, bad[:10]
    net.load_state_dict({k: sd[k] for k in own})
    return net.eval()


def dp2face(im, box):
    """Anonymizer.anonymize_detections for one face; box x, y, w, h in the frame."""
    import torch
    import torchvision.transforms.functional as F

    H, W = im.shape[:2]
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(W, int(box[0] + box[2])), min(H, int(box[1] + box[3]))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return im.copy()
    # expand_bbox_simple with ratio 0.4
    s, cx, cy = max(x1 - x0, y1 - y0) * 1.4, x0 + (x1 - x0) // 2, y0 + (y1 - y0) // 2
    a, b, c, d = (int(v) for v in (cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2))
    crop = np.zeros((d - b, c - a, 3), np.uint8)
    p, q, r, t = max(a, 0), max(b, 0), min(c, W), min(d, H)
    crop[q - b:t - b, p - a:r - a] = im[q:t, p:r]
    if crop.shape[0] * crop.shape[1] < 256 * 256:                                 # cut_pad_resize(fdf_resize=True)
        x = F.resize(torch.from_numpy(crop.transpose(2, 0, 1).copy()).float(), (256, 256), interpolation=F.InterpolationMode.BICUBIC, antialias=True).round().clamp(0, 255)
    else:
        x = torch.from_numpy(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()).float()
    f, mask = 256 / (c - a), torch.ones(1, 1, 256, 256)
    mx = [int(v * f) for v in (x0 - a, y0 - b, x1 - a, y1 - b)]
    mask[..., max(mx[1], 0):mx[3], max(mx[0], 0):mx[2]] = 0
    x = x.flip(0)[None] / 127.5 - 1                                               # BGR to RGB
    G = _dp2()
    with torch.no_grad():
        w = G.style_net.get_truncated(0, z=torch.zeros(1, 512))                   # truncation 0: the mean style, whatever z is
        y = G(condition=mask * x, mask=mask, w=w)["img"].add(1).div(2).clamp(0, 1).mul(255)[0]
    y = F.resize(y, (d - b, c - a), interpolation=F.InterpolationMode.BICUBIC, antialias=True).round().clamp(0, 255).byte().numpy()[::-1].transpose(1, 2, 0)
    m = F.resize(mask[0], (d - b, c - a), interpolation=F.InterpolationMode.NEAREST).numpy()[0] <= 0.5
    out = im.copy()
    roi, sel = out[q:t, p:r], m[q - b:t - b, p - a:r - a]
    roi[sel] = y[q - b:t - b, p - a:r - a][sel]
    return out


@functools.lru_cache(None)
def _maskrcnn():
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    return maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval()


def person_masks(im, score=0.3):
    """(n, H, W) bool, one mask per person. torchvision's Mask R-CNN stands in for the authors' (ResNeXt-101, detectron2); their score threshold."""
    import torch

    x = torch.from_numpy(im[..., ::-1].transpose(2, 0, 1).copy()).float() / 255
    with torch.no_grad():
        o = _maskrcnn()([x])[0]
    m = (o["masks"][:, 0] > 0.5)[(o["labels"] == 1) & (o["scores"] >= score)].numpy()
    return m[m.reshape(len(m), -1).any(1)] if len(m) else m


def _disk(n):
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return (x * x + y * y <= n * n)


@functools.lru_cache(None)
def _dp2_body():
    import torch

    _dp2_stubs()
    from dp2.generator.stylegan_unet import StyleGANUnet

    # configs/generators/stylegan_unet.py with configs/fdh/styleganL_nocse.py: the full-body generator without surface embeddings
    net = StyleGANUnet(imsize=(288, 160), im_channels=3, min_fmap_resolution=8, cnum=64, max_cnum_mul=8, n_middle_blocks=0, z_channels=512,
                       mask_output=True, conv_clamp=256, input_cse=False, scale_grad=True, cse_nc=16, w_dim=512, n_keypoints=17,
                       input_keypoints=False, input_keypoint_indices=[], fix_errors=False)
    ck = load("dp2_fdh_nocse.ckpt")
    sd = ck.get("EMA_generator", ck.get("running_average_generator"))
    own = net.state_dict()
    bad = [k for k, v in own.items() if k not in sd or sd[k].shape != v.shape]
    assert not bad, bad[:10]
    net.load_state_dict({k: sd[k] for k in own})
    return net.eval()


def dp2body(im, masks):
    """Anonymizer.anonymize_detections with PersonDetection (configs/anonymizers/FB_cse_mask.py, people without surface embedding), truncation 0:
    every person's pixels are removed and generated anew from the surroundings, small people first."""
    import torch
    import torchvision.transforms.functional as F

    G, bu = _dp2_body(), _module("dp2_box_utils", ROOT / "dp2" / "dp2" / "detection" / "box_utils.py")
    H, W = im.shape[:2]
    out = im.copy()
    for m in sorted(masks, key=lambda q: q.sum()):
        ys, xs = np.nonzero(m)
        box = torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        x0, y0, x1, y1 = (int(v) for v in bu.get_expanded_bbox(box, (H, W), torch.from_numpy(m), percentage_background=0.3, axis_minimum_expansion=0.1,
                                                                target_aspect_ratio=288 / 160))
        p, q, r, t = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        crop, seg = np.zeros((3, y1 - y0, x1 - x0), np.float32), np.zeros((1, y1 - y0, x1 - x0), np.float32)
        crop[:, q - y0:t - y0, p - x0:r - x0] = out[q:t, p:r, ::-1].transpose(2, 0, 1)
        seg[0, q - y0:t - y0, p - x0:r - x0] = m[q:t, p:r]
        near = (y1 - y0) < 288 and (x1 - x0) < 160                                 # cut_pad_resize
        x = F.resize(torch.from_numpy(crop), (288, 160), interpolation=F.InterpolationMode.NEAREST if near else F.InterpolationMode.BICUBIC, antialias=not near).round().clamp(0, 255)
        s = F.resize(torch.from_numpy(seg), (288, 160), interpolation=F.InterpolationMode.NEAREST) > 0.5
        k = torch.from_numpy(_disk(int((288 * 160) ** 0.5 * 0.02)))[None, None].float()
        s = torch.nn.functional.conv2d(s[None].float(), k, padding=k.shape[-1] // 2)[0] > 0.5
        mask = (~s)[None].float()                                                  # 1 = keep
        with torch.no_grad():
            w = G.style_net.get_truncated(0, z=torch.zeros(1, 512))
            y = G(condition=mask * (x[None] / 127.5 - 1), mask=mask, w=w)["img"].add(1).div(2).clamp(0, 1).mul(255)[0]
        y = F.resize(y, (y1 - y0, x1 - x0), interpolation=F.InterpolationMode.BICUBIC, antialias=True).round().clamp(0, 255).byte().numpy()[::-1].transpose(1, 2, 0)
        sel = F.resize(mask[0], (y1 - y0, x1 - x0), interpolation=F.InterpolationMode.NEAREST).numpy()[0] <= 0.5
        roi, sel = out[q:t, p:r], sel[q - y0:t - y0, p - x0:r - x0]
        roi[sel] = y[q - y0:t - y0, p - x0:r - x0][sel]
    return out


_LAST = {}


def whole_person(im, method):
    """personmask: every detected person's silhouette, grown by 5 % of its height, black; personbox: its bounding box, grown alike; dp2body."""
    key = hashlib.sha1(im.tobytes()).digest()
    if key not in _LAST:
        _LAST[key] = np.packbits(person_masks(im), axis=-1)
    masks = np.unpackbits(_LAST[key], axis=-1)[..., :im.shape[1]].astype(bool)
    if method == "dp2body":
        return dp2body(im, masks)
    out = im.copy()
    for m in masks:
        ys, xs = np.nonzero(m)
        g = max(1, int(round(0.05 * (ys.max() + 1 - ys.min()))))
        if method == "personbox":
            out[max(ys.min() - g, 0):ys.max() + 1 + g, max(xs.min() - g, 0):xs.max() + 1 + g] = 0
        else:
            out[cv2.dilate(m.astype(np.uint8), _disk(g).astype(np.uint8)) > 0] = 0
    return out
