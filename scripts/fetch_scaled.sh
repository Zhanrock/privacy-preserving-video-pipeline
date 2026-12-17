#!/usr/bin/env bash
# fetch_scaled.sh -- what eval_scaled.py needs beyond fetch_data.sh and fetch_heldout.sh:
# the SFace model (OpenCV zoo, Apache 2.0) and FaceNet (facenet-pytorch, MIT; weights trained on VGGFace2).
set -euo pipefail
cd "$(dirname "$0")/.."
M=models/face_recognition_sface_2021dec.onnx
[ -s "$M" ] || curl -fL --retry 5 --retry-delay 10 --connect-timeout 20 -o "$M" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
python -c "import torch" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cpu
python -c "import facenet_pytorch" 2>/dev/null || pip install -q --no-deps facenet-pytorch
python -c "import requests, tqdm" 2>/dev/null || pip install -q requests tqdm
python -c "import torchvision" 2>/dev/null || pip install -q torchvision --index-url https://download.pytorch.org/whl/cpu
