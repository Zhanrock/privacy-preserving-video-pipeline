"""
recognizers.py -- the face recognizers used as attackers, behind one interface
==============================================================================
load(name) returns f(list of 112x112 BGR crops aligned to the ArcFace template)
-> unit-norm embeddings. Used by eval_scaled.py. FaceNet needs torch and
facenet-pytorch, which scripts/fetch_scaled.sh installs; the others need neither.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NAMES = ("arcface", "facenet", "sface")
SFACE = REPO_ROOT / "models" / "face_recognition_sface_2021dec.onnx"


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
        from facenet_pytorch import InceptionResnetV1

        net = InceptionResnetV1(pretrained="vggface2").eval()

        def run(x):
            with torch.no_grad():
                return net(torch.from_numpy(x)).numpy()
        return lambda crops: _batches(crops, pre_facenet, run)
    if name == "sface":
        net = cv2.FaceRecognizerSF.create(str(SFACE), "")
        return lambda crops: _unit(np.concatenate([net.feature(c).copy() for c in crops]))
    raise ValueError(f"unknown recognizer {name}")
