#!/usr/bin/env bash
# fetch_heldout.sh -- build data/reid_gallery_heldout: the NEXT 100 LFW identities
# (>= 5 photos) after the 100 used for tuning. Called by experiments/run_one.sh
# (method "heldout") after scripts/fetch_data.sh. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/reid_gallery_heldout
[ -d "$OUT" ] && exit 0
mkdir -p /tmp/dl
T=/tmp/dl/lfw-funneled.tgz
for u in "https://ndownloader.figshare.com/files/5976015" "http://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz"; do
  echo "trying $u"
  curl -fL --retry 5 --retry-delay 10 --connect-timeout 20 -o "$T" "$u" && tar tzf "$T" > /dev/null && break
  rm -f "$T"
done
[ -s "$T" ] || { echo "FAILED: could not download LFW" >&2; exit 1; }
python scripts/prepare_lfw_gallery.py "$T" --ids 100 --skip 100 --per-id 5 --out "$OUT"
