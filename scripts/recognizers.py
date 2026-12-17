"""
recognizers.py -- the face recognizers used as attackers, behind one interface
==============================================================================
load(name) returns f(list of 112x112 BGR crops aligned to the ArcFace template)
-> unit-norm embeddings. Used by eval_scaled.py. FaceNet needs torch and
facenet-pytorch, which scripts/fetch_scaled.sh installs; the others need neither.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NAMES = ("arcface", "facenet", "sface")
SFACE = REPO_ROOT / "models" / "face_recognition_sface_2021dec.onnx"

# Official facenet-pytorch release (MIT), in the old pickle format that torch.load refuses by default. The file with
# this hash was inspected on 2026-12-17: its pickles name only tensor and OrderedDict constructors, so it may be unpickled.
FACENET = REPO_ROOT / "models" / "facenet_vggface2.pt"
FACENET_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
FACENET_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"


def _unit(x):
    x = np.asarray(x, np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def _batches(crops, pre, run, batch=32):
    out = [run(np.stack([pre(c) for c in crops[i:i + batch]])) for i in range(0, len(crops), batch)]
    return _unit(np.concatenate(out))


def _rgb(c):
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def pre_arcface(c):
    return ((_rgb(c).astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)


def pre_facenet(c):
    # fixed_image_standardization of facenet-pytorch at its 160 px input
    big = cv2.resize(_rgb(c), (160, 160), interpolation=cv2.INTER_LINEAR)
    return ((big.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)


def load_facenet(path: Path = FACENET):
    import torch
    from facenet_pytorch import InceptionResnetV1

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FACENET_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FACENET_SHA256:
        raise RuntimeError(f"{path} is not the pinned FaceNet file, refusing to unpickle it")
    net = InceptionResnetV1(pretrained=None, classify=False)
    r = net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
    if r.missing_keys or any(not k.startswith("logits.") for k in r.unexpected_keys):
        raise RuntimeError(f"FaceNet weights do not fit: {r}")
    return net.eval()


def load(name: str):
    if name == "arcface":
        import onnxruntime as ort

        from privacy_pipeline.attacks.reid_eval import DEFAULT_ARCFACE

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 2
        opts.log_severity_level = 3
        s = ort.InferenceSession(DEFAULT_ARCFACE, opts, providers=["CPUExecutionProvider"])
        key = s.get_inputs()[0].name
        return lambda crops: _batches(crops, pre_arcface, lambda x: s.run(None, {key: x})[0])
    if name == "facenet":
        import torch

        net = load_facenet()

        def run(x):
            with torch.no_grad():
                return net(torch.from_numpy(x)).numpy()
        return lambda crops: _batches(crops, pre_facenet, run)
    if name == "sface":
        net = cv2.FaceRecognizerSF.create(str(SFACE), "")
        return lambda crops: _unit(np.concatenate([net.feature(c).copy() for c in crops]))
    raise ValueError(f"unknown recognizer {name}")
