#!/usr/bin/env bash
# fetch_scaled.sh -- what eval_scaled.py needs beyond fetch_data.sh and fetch_heldout.sh:
# the SFace model (OpenCV zoo, Apache 2.0) and FaceNet (facenet-pytorch, MIT; weights trained on VGGFace2).
# Each recognizer is fetched on its own: if one cannot be had, eval_scaled.py records it as missing and goes on.
set -uo pipefail
cd "$(dirname "$0")/.."
M=models/face_recognition_sface_2021dec.onnx
for u in "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
         "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"; do
  [ -s "$M" ] && break
  echo "trying $u"
  # a git-lfs pointer file is ~130 bytes; the model is tens of MB
  curl -fL --retry 3 --retry-delay 10 --connect-timeout 20 -o "$M.part" "$u" && [ "$(stat -c %s "$M.part")" -gt 1000000 ] && mv "$M.part" "$M"
done
[ -s "$M" ] || echo "WARNING: SFace model not available"
python -c "import torch, torchvision" 2>/dev/null || pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -c "import requests, tqdm" 2>/dev/null || pip install -q requests tqdm
python -c "import facenet_pytorch" 2>/dev/null || pip install -q --no-deps facenet-pytorch
python -c "import facenet_pytorch, numpy; print('facenet ok, numpy', numpy.__version__)" || echo "WARNING: FaceNet not available"
exit 0
