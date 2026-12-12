#!/usr/bin/env bash
# fetch_data.sh -- download everything the TextGrad / re-ID experiments need
# Called by .github/workflows/experiments.yml (prepare job); also works by hand
# on any Linux machine. Idempotent: skips whatever is already in place.
#   WIDER FACE val + split  -> data/test_images/...   (paths benchmark_detectors.py expects)
#   LFW funneled            -> data/lfw/ -> data/reid_gallery (100 ids x 5)
#   YuNet ONNX              -> models/
#   insightface buffalo_l   -> ~/.insightface/models/buffalo_l (ArcFace + RetinaFace)
set -euo pipefail
cd "$(dirname "$0")/.."

get() {  # get <out> <url>...  -- first URL that works wins
  local out=$1; shift
  for u in "$@"; do
    echo "trying $u"
    if curl -fL --retry 3 --connect-timeout 20 -o "$out" "$u"; then return 0; fi
  done
  echo "FAILED: could not download $out" >&2; return 1
}

T=data/test_images
if [ ! -f "$T/wider_face_split/wider_face_split/wider_face_val_bbx_gt.txt" ]; then
  mkdir -p "$T/WIDER_val" "$T/wider_face_split" /tmp/dl
  HF=https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data
  get /tmp/dl/WIDER_val.zip "$HF/WIDER_val.zip"
  get /tmp/dl/wider_face_split.zip "$HF/wider_face_split.zip" \
      "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip"
  unzip -q -o /tmp/dl/WIDER_val.zip -d "$T/WIDER_val"
  unzip -q -o /tmp/dl/wider_face_split.zip -d "$T/wider_face_split"
fi
ls "$T/WIDER_val/WIDER_val/images" | head -2
test -f "$T/wider_face_split/wider_face_split/wider_face_val_bbx_gt.txt"

if [ ! -d data/reid_gallery ]; then
  mkdir -p /tmp/dl
  get /tmp/dl/lfw-funneled.tgz \
      "https://ndownloader.figshare.com/files/5976015" \
      "http://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz"
  python scripts/prepare_lfw_gallery.py /tmp/dl/lfw-funneled.tgz --ids 100 --per-id 5
fi

mkdir -p models
[ -s models/face_detection_yunet_2023mar.onnx ] || get models/face_detection_yunet_2023mar.onnx \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

B=~/.insightface/models/buffalo_l
if [ ! -f "$B/w600k_r50.onnx" ]; then
  mkdir -p "$B"
  get /tmp/buffalo_l.zip "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
  unzip -q -o /tmp/buffalo_l.zip -d "$B"
  # some zips nest the files one folder down
  [ -f "$B/w600k_r50.onnx" ] || mv "$B"/*/*.onnx "$B"/
fi
ls -la models "$B"
echo "fetch_data: done"
