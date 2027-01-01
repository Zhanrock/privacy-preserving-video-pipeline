#!/usr/bin/env bash
# fetch_third_party.sh -- published code and weights used as they are (run 2026-12-31-a). Nothing here is copied into this repository.
#   osnet    OSNet-AIN, person re-identification (Zhou et al., TPAMI 2021), MIT; MSMT17 weights of the authors
#   gfpgan   GFPGAN v1.4, blind face restoration (Wang et al., CVPR 2021), Apache 2.0
#   dp2      DeepPrivacy2, face generator FDF256 (Hukkelas and Lindseth, WACV 2023), Apache 2.0; sg3_torch_utils in it: NVIDIA, research use only
# Commits are pinned; scripts/third_party.py loads only files that hold nothing but tensors and records their hashes.
set -uo pipefail
D=${THIRD_PARTY:-/tmp/third_party}; mkdir -p $D/weights
clone() { [ -d $D/$1/.git ] && return; git init -q $D/$1 && git -C $D/$1 fetch -q --depth 1 https://github.com/$2 $3 && git -C $D/$1 checkout -q FETCH_HEAD; git -C $D/$1 rev-parse HEAD; }
get() { [ -s $D/weights/$1 ] || curl -fL --retry 6 --retry-delay 20 -sS -o $D/weights/$1 "$2"; ls -la $D/weights/$1; sha256sum $D/weights/$1; }
for w in "$@"; do case $w in
  osnet)  clone osnet KaiyangZhou/deep-person-reid f8cd150fdf77e8d9e1ed143b7f308c2c609ded50
          H=https://huggingface.co/kaiyangzhou/osnet/resolve/main
          get osnet_ain.pth "$H/osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
          get osnet.pth "$H/osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth" ;;
  gfpgan) clone gfpgan TencentARC/GFPGAN 7552a7791caad982045a7bbe5634bbf1cd5c8679
          get gfpgan.pth https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth ;;
  dp2)    clone dp2 hukkelas/deep_privacy2 f4d8f09d1eb8f758c89cf1795ae41f20533942d3
          W=$D/weights/dp2_fdf256.ckpt; M=e8e32190528af2ed75f0cb792b7f2b07      # the checksum in the authors' configs/fdf/stylegan.py
          for u in "https://api.loke.aws.unit.no/dlr-gui-backend-resources-content/v2/contents/links/89660f04-5c11-4dbf-adac-cbe2f11b0aeea25cbf78-7558-475a-b3c7-03f5c10b7934646b0720-ca0a-4d53-aded-daddbfa45c9e" \
                   "https://huggingface.co/spaces/haakohu/deep_privacy2_face/resolve/main/torch_home/hub/checkpoints/89660f04-5c11-4dbf-adac-cbe2f11b0aeea25cbf78-7558-475a-b3c7-03f5c10b7934646b0720-ca0a-4d53-aded-daddbfa45c9e"; do
            echo "$M  $W" | md5sum -c - 2>/dev/null && break
            rm -f $W; curl -fL --retry 4 --retry-delay 15 -sS -o $W "$u" || echo "failed: $u"
          done
          echo "$M  $W" | md5sum -c - ;;
  dp2body) W=$D/weights/dp2_fdh_nocse.ckpt; M=fda0d809741bc67487abada793975c37      # the checksum in the authors' configs/fdh/styleganL_nocse.py
          [ -s $W ] || curl -fL --retry 4 --retry-delay 15 -sS -o $W https://folk.ntnu.no/haakohu/checkpoints/deep_privacy2/fdh_styleganL_nocse.ckpt
          echo "$M  $W" | md5sum -c - ;;
esac; done
