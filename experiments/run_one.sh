#!/usr/bin/env bash
# run_one.sh <method> <scale> <rep> <outdir> -- one cell of experiments/plan.json
# Called by .github/workflows/experiments.yml (run job). Lives on the request
# branch, so new methods need no change to the workflow on main.
# Optional plan keys (from 2026-12-14-a): "seed_offset" (baseline seed = rep + offset, so a
# new plan draws new random/TPE samples) and "start_seed_base" (every method of repeat r starts
# from search_space.start_point(start_seed_base + r) instead of the shared initial config).
set -Eeuo pipefail
M=$1; S=$2; R=$3; O=$4
# The workflow sends this script's output to a log file that is only committed when the whole run ends.
# On failure, also show its tail in the job log, so a broken method can be seen at once.
trap 'tail -n 40 "$O/${M}_x${S}_r${R}.log" > /proc/$PPID/fd/1 2>/dev/null || true' ERR
read EVALS SAMPLE TEMP OFF SSB < <(python -c "import json;p=json.load(open('experiments/plan.json'));print(p['evals'],p['sample_size'],p.get('temperature',0.7),p.get('seed_offset',0),p.get('start_seed_base','none'))")
TAG=${M}_x${S}_r${R}
SEED=$((R + OFF))
START=""; [[ "$SSB" != "none" ]] && START="--start-seed $((SSB + R))"
# Optional plan key "start_seeds" (2026-12-18): an explicit start seed per repeat, so a new baseline can reuse the
# starts of several earlier runs (here 14-a, 14-b and 15-a, the runs behind the 10-evaluation claim).
SS=$(python -c "import json,sys;p=json.load(open('experiments/plan.json'));s=p.get('start_seeds');print(s[$R] if s else '')")
[[ -n "$SS" ]] && START="--start-seed $SS"
G="--reid-gallery data/reid_gallery --reid-scale $S --sample-size $SAMPLE"
case $M in
  random)           python scripts/random_search_baseline.py $G --evals $EVALS --seed $SEED --out $O/$TAG.json ;;
  textgrad)         python scripts/textgrad_pipeline_v2.py --optimize --iterations $EVALS $G --temperature $TEMP --out $O/$TAG.json ;;
  textgrad_compact) python scripts/textgrad_compact.py --iterations $EVALS $G --temperature $TEMP $START --out $O/$TAG.json ;;
  textgrad_compact_dedup) python scripts/textgrad_compact.py --iterations $EVALS $G --temperature $TEMP --dedup 2 $START --out $O/$TAG.json ;;
  opro)             python scripts/opro_search.py --iterations $EVALS $G --temperature $TEMP $START --out $O/$TAG.json ;;
  opro_t1)          python scripts/opro_search.py --iterations $EVALS $G --temperature 1.0 --name opro_t1 $START --out $O/$TAG.json ;;
  opro_dedup)       PRIVGRAD_MAX_USD=${PRIVGRAD_MAX_USD_OPRO:-0.08} python scripts/opro_search.py --iterations $EVALS $G --temperature $TEMP --dedup 2 --name opro_dedup $START --out $O/$TAG.json ;;
  opro_explore)     PRIVGRAD_MAX_USD=${PRIVGRAD_MAX_USD_OPRO:-0.065} python scripts/opro_search.py --iterations $EVALS $G --temperature $TEMP --dedup 2 --explore 3 --name opro_explore $START --out $O/$TAG.json ;;
  opro_tpe)         PRIVGRAD_MAX_USD=${PRIVGRAD_MAX_USD_OPRO:-0.03} python scripts/opro_search.py --iterations $EVALS $G --temperature $TEMP --dedup 2 --tpe-after 5 --seed $SEED --name opro_tpe $START --out $O/$TAG.json ;;
  heldout)          # free: re-score committed best configs on unseen images and identities, both face scales
                    bash scripts/fetch_heldout.sh
                    python scripts/eval_heldout.py --rep $R --runs results/2026-12-14-b results/2026-12-15-a --gallery data/reid_gallery_heldout --out $O/$TAG.json ;;
  attackers)        # free: score audit settings and committed best configs against attackers that know the setting
                    python scripts/eval_attackers.py --reid-gallery data/reid_gallery --reid-scale $S --part $R --parts 10 --runs results/2026-12-14-b results/2026-12-15-a results/2026-12-15-b --out $O/$TAG.json ;;
  trained_attacker) # free: linear head trained on anonymized photos of ~1,480 other LFW people, per setting
                    bash scripts/fetch_heldout.sh   # leaves the LFW archive in /tmp/dl and builds the held-out gallery
                    python scripts/eval_trained_attacker.py --lfw /tmp/dl/lfw-funneled.tgz --reid-gallery data/reid_gallery --exclude data/reid_gallery_heldout --reid-scale $S --part $R --parts 10 --runs results/2026-12-16-a --out $O/$TAG.json ;;
  scaled)           # free: rescore run 2026-12-16-a's audit settings and best configurations on all LFW people, three recognizers
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts 10 --runs results/2026-12-16-a --out $O/$TAG.json ;;
  scaled_facenet)   # free: the settings of "scaled", with the recognizer that did not load in 2026-12-17-b
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --recognizers facenet --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts 10 --runs results/2026-12-16-a --out $O/$TAG.json ;;
  scaled_short)     # free: best of the first 10 and 20 evaluations of the runs behind the 10-evaluation claim, all LFW people
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --budgets 10 20 --recognizers arcface facenet sface --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts 10 --runs results/2026-12-14-a results/2026-12-14-b results/2026-12-15-a --out $O/$TAG.json ;;
  scaled_base10)    # free (2026-12-18-b): best of 10 of the no-search and seeded baselines of 2026-12-18-a on all LFW people, three recognizers
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --budgets 10 --methods sweep bisect tpe_seeded --recognizers arcface facenet sface --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts 10 --runs results/2026-12-18-a --out $O/$TAG.json ;;
  scaled_grid)      # free (2026-12-21-b, review S3): regular strength grid on all LFW people, ArcFace; which utility is left under a re-ID cap
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    P=$(python -c "import json;print(json.load(open('experiments/plan.json'))['repeats'])")
                    python scripts/eval_scaled.py --grid --recognizers arcface --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts $P --out $O/$TAG.json ;;
  scaled_grid_xattk) # free (2026-12-23-a): the 21-b strength grid scored by two other attackers (FaceNet, SFace); does the 29 px result of 21-b hold beyond ArcFace?
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    P=$(python -c "import json;print(json.load(open('experiments/plan.json'))['repeats'])")
                    python scripts/eval_scaled.py --grid --recognizers facenet sface --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts $P --out $O/$TAG.json ;;
  extra_grid)       # free (2026-12-26-a, mock review 2 S2/S4): DP-Pix (Fan 2018 defaults) and the deface tool's defaults on all LFW people, three attackers
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    P=$(python -c "import json;print(json.load(open('experiments/plan.json'))['repeats'])")
                    python scripts/eval_scaled.py --extra --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts $P --out $O/$TAG.json ;;
  chokepoint_check) # free (2026-12-18-b): detection on ChokePoint crops vs LFW faces cut to ChokePoint's crop format (review M1)
                    bash scripts/fetch_heldout.sh
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    [ -s /tmp/cp/P1E.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/P1E.tar.xz "$Z/P1E.tar.xz?download=1"
                    python scripts/chokepoint_check.py --faces /tmp/cp/P1E.tar.xz --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts 10 --runs results/2026-12-16-a --out $O/$TAG.json ;;
  chokepoint)       # free: audit settings and best configurations on surveillance video (CC BY-NC 4.0)
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --parts 10 --runs results/2026-12-16-a --out $O/$TAG.json ;;
  chokepoint_split) # free (2026-12-20-b, review M1): candidates for split-half tuning on ChokePoint (audit grid, LFW-tuned bests of 16-a and 18-a,
                    # 60 random anonymization settings), ArcFace only, per-probe re-detection flags stored; analysis in scripts/analyze_20b.py
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    P=$(python -c "import json;print(json.load(open('experiments/plan.json'))['repeats'])")
                    python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S \
                      --part $R --parts $P --recognizers arcface --extra 60 --extra-seed 2020 --runs results/2026-12-16-a results/2026-12-18-a --out $O/$TAG.json ;;
  chokepoint_grid)  # free (2026-12-24-a): the 21-b strength grid on ChokePoint, three attackers; does the 29 px cap result carry over to video?
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    P=$(python -c "import json;print(json.load(open('experiments/plan.json'))['repeats'])")
                    python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S \
                      --part $R --parts $P --recognizers arcface facenet sface --grid --out $O/$TAG.json ;;
  recall_full)      # free: detector recall on all of WIDER FACE val; one detector per repeat, face scale does not matter
                    if [[ "$S" == "1" || "$S" == "1.0" ]] && (( R < 3 )); then python scripts/eval_recall_full.py --part $R --out $O/$TAG.json
                    else echo '{"method": "recall_full", "skipped": true}' > $O/$TAG.json; fi ;;
  recall_small)     # free (2026-12-19, review S1): recall of WIDER FACE val faces 20-40 px after scaling, one detector per repeat
                    if [[ "$S" == "1" || "$S" == "1.0" ]] && (( R < 3 )); then python scripts/eval_recall_full.py --part $R --min-px 20 --max-px 40 --out $O/$TAG.json
                    else echo '{"method": "recall_small", "skipped": true}' > $O/$TAG.json; fi ;;
  person_utility)   # free (2026-12-19-b, review M4): person detections (YOLOX-S if its model downloads, HOG always) on clear vs anonymized WIDER val images
                    Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                    if [ ! -s $Y ]; then
                      for u in https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx \
                               https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx; do
                        curl -fL --retry 3 --retry-delay 10 -o $Y "$u" && [ $(stat -c %s $Y) -gt 1000000 ] && break; rm -f $Y
                      done
                    fi
                    ls -la models/ ; sha256sum $Y 2>/dev/null || echo "YOLOX model not available: HOG only"
                    python scripts/eval_person_utility.py --runs results/2026-12-16-a results/2026-12-18-a --part $R --parts 10 --out $O/$TAG.json ;;
  person_utility_bins) # free (2026-12-20-a, review M4 follow-up): as person_utility, plus agreement by face-size bin and at IoU 0.3
                    # (2026-12-19-b, review M4): person detections (YOLOX-S if its model downloads, HOG always) on clear vs anonymized WIDER val images
                    Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                    if [ ! -s $Y ]; then
                      for u in https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx \
                               https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx; do
                        curl -fL --retry 3 --retry-delay 10 -o $Y "$u" && [ $(stat -c %s $Y) -gt 1000000 ] && break; rm -f $Y
                      done
                    fi
                    ls -la models/ ; sha256sum $Y 2>/dev/null || echo "YOLOX model not available: HOG only"
                    python scripts/eval_person_utility.py --runs results/2026-12-16-a results/2026-12-18-a --part $R --parts 10 --breakdown --out $O/$TAG.json ;;
  person_pad0|person_padrel|person_pad0_min20) # free (2026-12-25-a, mock review 2 S1): person_utility_bins with padding 0, padding 15 % of face width, or padding 0 and only faces >= 20 px anonymized
                    Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                    if [ ! -s $Y ]; then
                      for u in https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx \
                               https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx; do
                        curl -fL --retry 3 --retry-delay 10 -o $Y "$u" && [ $(stat -c %s $Y) -gt 1000000 ] && break; rm -f $Y
                      done
                    fi
                    ls -la models/ ; sha256sum $Y 2>/dev/null || echo "YOLOX model not available: HOG only"
                    case "$M" in person_pad0) PA="--pad 0";; person_padrel) PA="--pad rel0.15";; person_pad0_min20) PA="--pad 0 --min-anon-face 20";; esac
                    python scripts/eval_person_utility.py --runs results/2026-12-16-a results/2026-12-18-a --part $R --parts 10 --breakdown $PA --out $O/$TAG.json ;;
  r30a)             # free (2026-12-30-a, mock review 2026-12-29d): one job per repeat, see scripts/analyze_30a.py
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python -c "import av" 2>/dev/null || pip install -q av
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 16 )); then
                      python scripts/eval_restorer.py --settings gaussian_r80_p0 gaussian_r90_p8 gaussian_r90_p15 pixelate_r8_p8 pixelate_r8_p15 gaussian_r85_p8 gaussian_r90_p0 \
                        gaussian_r70_p15@fant pixelate_r7_p8@fant pixelate_r6_p8@fant gaussian_r70_p15@h23 pixelate_r7_p8@h23 pixelate_r6_p8@h23 \
                        gaussian_r70_p15@h33 pixelate_r7_p8@h33 pixelate_r6_p8@h33 avgface_p8 --lfw $L --reid-scale $S --part $R --max-minutes 140 --out $O/$TAG.json
                    elif (( R == 17 )); then
                      python scripts/eval_scaled.py --keys clear solid avgface_p8 avgface_p0 gaussian_r70_p15 pixelate_r7_p8 --lfw $L --reid-scale $S --part 0 --parts 1 --out $O/$TAG.json
                    elif (( R == 18 )); then
                      python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                      python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                      python scripts/eval_finetuned_arcface.py --settings avgface_p8 --lfw $L --reid-scale $S --part 0 --out $O/$TAG.json
                    elif (( R <= 21 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw $L --reid-scale $S \
                        --recognizers arcface --restore avgface_p8 gaussian_r70_p15 pixelate_r7_p8 --part $((R - 19)) --parts 3 --out $O/$TAG.json
                    elif [[ "$S" == "1" || "$S" == "1.0" ]]; then
                      Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                      if [ ! -s $Y ]; then
                        for u in https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx \
                                 https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx; do
                          curl -fL --retry 3 --retry-delay 10 -o $Y "$u" && [ $(stat -c %s $Y) -gt 1000000 ] && break; rm -f $Y
                        done
                      fi
                      python scripts/eval_person_utility.py --keys avgface_p0 avgface_p8 avgface_p15 solid_p0 solid_p8 solid_p15 gaussian_r70_p0 gaussian_r70_p8 gaussian_r70_p15 \
                        --part 0 --parts 1 --breakdown --out $O/$TAG.json
                    else echo '{"method": "person_utility", "results": []}' > $O/$TAG.json; fi ;;
  r30b)             # free (2026-12-30-b): the average-head mask, and an attacker who aligns on the box; see scripts/analyze_30b.py
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 11 )); then
                      python scripts/eval_restorer.py --settings avghead_q10 avghead_q25 avghead_q40 solid@box solid_p8@box deface@box dppix@box pixelate_r7_p8@box \
                        pixelate_r6_p8@box pixelate_r4_p0@box gaussian_r70_p15@box blackbox_q25@box --lfw $L --reid-scale $S --part $R --out $O/$TAG.json
                    elif (( R <= 16 )); then
                      python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                      python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                      python scripts/eval_finetuned_arcface.py --settings avghead_q10 avghead_q25 avghead_q40 solid@box blackbox_q25@box --lfw $L --reid-scale $S --part $((R - 12)) --out $O/$TAG.json
                    elif (( R == 17 )); then
                      python scripts/eval_scaled.py --keys clear avghead_q10 avghead_q25 avghead_q40 --lfw $L --reid-scale $S --part 0 --parts 1 --out $O/$TAG.json
                    elif (( R <= 19 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw $L --reid-scale $S \
                        --recognizers arcface --box-align --restore avghead_q25 gaussian_r70_p15 solid pixelate_r7_p8 --part $((R - 18)) --parts 2 --out $O/$TAG.json
                    elif [[ "$S" == "1" || "$S" == "1.0" ]]; then
                      Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                      if [ ! -s $Y ]; then
                        for u in https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx \
                                 https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx; do
                          curl -fL --retry 3 --retry-delay 10 -o $Y "$u" && [ $(stat -c %s $Y) -gt 1000000 ] && break; rm -f $Y
                        done
                      fi
                      python scripts/eval_person_utility.py --keys avghead_q10 avghead_q25 avghead_q40 blackbox_q10 blackbox_q25 blackbox_q40 \
                        --part 0 --parts 1 --breakdown --out $O/$TAG.json
                    else echo '{"method": "person_utility", "results": []}' > $O/$TAG.json; fi ;;
  r30c)             # free (2026-12-30-c, mock review 2026-12-30c): attackers who look around the mask, and ChokePoint's full frames; see scripts/analyze_30c.py
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R == 0 )); then
                      python -c "import base64,json,sys;json.dump({'png':base64.b64encode(open('/tmp/average_face_wide.png','rb').read()).decode()},open(sys.argv[1],'w'))" $O/average_head_x$S.json
                      python scripts/eval_context.py --keys clear avghead_q25 blackbox_q25 avghead_q40 solid gaussian_r70_p15 blackbox_q60 bgonly_q60 --lfw $L --reid-scale $S --out $O/$TAG.json
                    elif (( R <= 3 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E Still groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      ls -la /tmp/cp
                      case $R in 1) K="clear avghead_q25 solid"; Q="avghead_q25 solid";; 2) K="gaussian_r70_p15 pixelate_r7_p8"; Q=$K;; 3) K="gaussian_r50_p8 blackbox_q25"; Q=$K;; esac
                      python scripts/eval_fullframe.py --data /tmp/cp --lfw $L --reid-scale $S --keys $K --restore $Q --out $O/$TAG.json
                    elif [[ "$S" == "1" || "$S" == "1.0" ]]; then
                      python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                      python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                      python scripts/eval_finetuned_arcface.py --settings avghead_q25@v2 avghead_q25@v3 bgonly_q60@v3 --lfw $L --reid-scale $S --part $((R - 4)) --out $O/$TAG.json
                    else echo '{"method": "finetuned_arcface", "results": []}' > $O/$TAG.json; fi ;;
  r30d)             # free (2026-12-30-d): the video tests of 17-c, 20-b and 24-a on ChokePoint's full frames, and the background control of 30-c; see scripts/analyze_30d.py
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R == 13 )); then
                      python scripts/eval_context.py --keys bgonly_q60 blackbox_q60 --lfw $L --reid-scale $S --out $O/$TAG.json
                    else
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E Still groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      if (( R <= 7 )); then Q="--runs results/2026-12-16-a results/2026-12-18-a --part $R --parts 8"; else Q="--grid --part $((R - 8)) --parts 5"; fi
                      python scripts/eval_fullframe.py --data /tmp/cp --lfw $L --reid-scale $S $Q --out $O/$TAG.json
                    fi ;;
  r30e)             # free (2026-12-30-e): the restoring attacker on full video frames, on the grid settings that hold the linear head to 10 %; see scripts/analyze_30e.py
                    if [[ "$S" == "1" || "$S" == "1.0" ]]; then K=(gaussian_r100_p15 gaussian_r95_p15 gaussian_r90_p15 gaussian_r95_p8 gaussian_r90_p8 gaussian_r85_p15 gaussian_r85_p8 gaussian_r80_p15 gaussian_r80_p8)
                    else K=(pixelate_r4_p8 pixelate_r5_p8 pixelate_r5_p15 gaussian_r115_p8 gaussian_r120_p8 gaussian_r110_p8 gaussian_r115_p15 pixelate_r6_p8 gaussian_r95_p15 gaussian_r120_p15); fi
                    if (( R >= ${#K[@]} )); then echo '{"method": "fullframe", "results": []}' > $O/$TAG.json; else
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    for f in P1E Still groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    python scripts/eval_fullframe.py --data /tmp/cp --lfw $L --reid-scale $S --keys ${K[$R]} --restore ${K[$R]} --out $O/$TAG.json; fi ;;
  r30f)             # free (2026-12-30-f, mock review 2026-12-30d): three detectors, the restoring attacker on the rest of the grid, the fine-tuned attacker on video; see scripts/analyze_30f.py
                    ONE=0; [[ "$S" == "1" || "$S" == "1.0" ]] && ONE=1
                    if (( ONE )); then K=(pixelate_r6_p0 pixelate_r7_p0 pixelate_r4_p15 pixelate_r4_p8 pixelate_r5_p15 gaussian_r115_p0 gaussian_r105_p0 gaussian_r120_p0 gaussian_r110_p0 gaussian_r100_p0 pixelate_r8_p0 pixelate_r9_p15 gaussian_r95_p0 pixelate_r9_p8 gaussian_r120_p8 gaussian_r115_p8 gaussian_r110_p8 gaussian_r105_p8 gaussian_r120_p15 gaussian_r100_p15)
                    else K=(pixelate_r4_p8 pixelate_r4_p15 pixelate_r5_p15 gaussian_r120_p0 gaussian_r115_p0 gaussian_r110_p0 gaussian_r105_p0 gaussian_r100_p0 gaussian_r95_p0 gaussian_r120_p8 gaussian_r110_p8 gaussian_r115_p8 gaussian_r105_p8 gaussian_r120_p15 gaussian_r115_p15 gaussian_r110_p15 gaussian_r105_p15); fi
                    # 0-3 detectors on the grid, 4-6 video, then the restorer; at 29 px 24-26 are empty
                    N=$((R - 7))
                    if (( N >= ${#K[@]} )); then echo '{"method": "restorer", "results": []}' > $O/$TAG.json; exit 0; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 3 )); then
                      python scripts/eval_scaled.py --keys grid --detect-only --recognizers arcface --lfw $L --reid-scale $S --part $R --parts 4 --out $O/$TAG.json
                    elif (( R <= 6 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E Still groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      if (( ONE )); then case $R in 4) Q="avghead_q25 blackbox_q25 solid clear";; 5) Q="gaussian_r50_p8 gaussian_r70_p15 pixelate_r7_p8";; 6) Q="gaussian_r80_p15 gaussian_r95_p15";; esac
                      else case $R in 4) Q="avghead_q25 gaussian_r110_p8 gaussian_r50_p8";; 5) Q="gaussian_r120_p8 blackbox_q25 gaussian_r70_p15";; 6) Q="pixelate_r5_p8 pixelate_r7_p8 gaussian_r95_p15";; esac
                        python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                        python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"; fi
                      # the fine-tuned attacker only on the setting that survived 30-e
                      if (( ONE )); then python scripts/eval_fullframe.py --data /tmp/cp --lfw $L --reid-scale $S --detectors --keys $Q --out $O/$TAG.json
                      else case $R in 4) FT=gaussian_r110_p8;; 5) FT=gaussian_r120_p8;; 6) FT=pixelate_r5_p8;; esac
                        python scripts/eval_fullframe.py --data /tmp/cp --lfw $L --reid-scale $S --detectors --keys $Q --finetune-keys $FT --out $O/$TAG.json; fi
                    else python scripts/eval_restorer.py --settings ${K[$N]}@box --lfw $L --reid-scale $S --part 0 --out $O/$TAG.json; fi ;;
  r30g)             # free (2026-12-30-g): the six grid settings whose detector pass 30-f cut off by its time limit
                    if [[ "$S" == "1" || "$S" == "1.0" ]]; then K="pixelate_r5_p15 gaussian_r110_p15 gaussian_r90_p15 pixelate_r9_p15"; else K="pixelate_r5_p15 pixelate_r9_p15"; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --keys $K --detect-only --recognizers arcface --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part 0 --parts 1 --out $O/$TAG.json ;;
  r31d)             # free (2026-12-31-d): the three DeepPrivacy2 pieces that the time limit cut in 31-b
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    ONE=0; [[ "$S" == "1" || "$S" == "1.0" ]] && ONE=1
                    if (( ! ONE && R == 0 )); then echo '{"method": "none"}' > $O/$TAG.json; exit 0; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python -c "import resize_right, easydict, tqdm" 2>/dev/null || pip install -q --no-deps resize-right easydict tqdm
                    python -c "import pkg_resources, torch.utils.cpp_extension" 2>/dev/null || pip install -q "setuptools<80"
                    bash scripts/fetch_third_party.sh dp2
                    if (( R == 0 )); then
                      python scripts/make_average_face.py --lfw /tmp/dl/lfw-funneled.tgz --out /tmp/average_face.png
                      python -W ignore scripts/eval_restorer.py --detectors --settings dp2face@box --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part 0 --max-minutes 165 --out $O/$TAG.json
                    else
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -sS -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                      [ -s $Y ] || curl -fL --retry 5 --retry-delay 10 -o $Y https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
                      python -W ignore scripts/eval_tracking.py --data /tmp/cp --reid-scale $S --key dp2face --part $((ONE ? 10 : 11)) --parts 12 --max-minutes 160 --out $O/$TAG.json
                    fi ;;
  r0101c|r0101d)    # free (2027-01-01-c, -d, mock review 2027-01-01c): attackers trained on covered footage of other people; see scripts/analyze_0101c.py
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    L=/tmp/dl/lfw-funneled.tgz; bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh; python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    P=P1E; Q=P2E; (( R % 2 )) && { P=P2E; Q=P1E; }
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    W=$(( R * 300 )); [[ "$S" == "0.3" ]] && W=$(( W + 150 )); sleep $W       # the host limits requests (run -c failed on that): one job after the other, exponential back-off
                    for f in groundtruth P1E P1E_S1 P1E_S2 P1E_S3 P1E_S4 P2E P2E_S1 P2E_S2 P2E_S3 P2E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 14 --retry-max-time 5400 -sS -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; sleep 5; done
                    bash scripts/fetch_third_party.sh osnet
                    K="personbox personmask avghead_q25"
                    python -W ignore scripts/eval_person_reid.py --train 12 --data /tmp/cp --portal $P --gallery-portal $Q --reid-scale $S --keys $K --out $O/$TAG.json ;;
  r0101b)           # free (2027-01-01-b, mock review 2027-01-01b): restoring and fine-tuning together; the whole person covered or replaced; see scripts/analyze_0101b.py
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    L=/tmp/dl/lfw-funneled.tgz; ONE=0; [[ "$S" == "1" || "$S" == "1.0" ]] && ONE=1
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh; python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 3 )); then
                      python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                      python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                      K=(gaussian_r70_p15 avghead_q25 pixelate_r4_p15 pixelate_r4_p8); (( ONE )) || K[3]=gaussian_r120_p8
                      python scripts/eval_finetuned_arcface.py --settings ${K[$R]}@box@restored --lfw $L --reid-scale $S --part 0 --max-minutes 320 --out $O/$TAG.json
                    else
                      P=P1E; Q=P2E; (( R % 2 )) && { P=P2E; Q=P1E; }
                      mkdir -p /tmp/cp models; Z=https://zenodo.org/records/815657/files
                      for f in groundtruth P1E P1E_S1 P1E_S2 P1E_S3 P1E_S4 P2E P2E_S1 P2E_S2 P2E_S3 P2E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -sS -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      Y=models/object_detection_yolox_2022nov.onnx
                      [ -s $Y ] || curl -fL --retry 5 --retry-delay 10 -o $Y https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
                      bash scripts/fetch_third_party.sh osnet
                      K="clear personmask personbox"
                      if (( R >= 6 )); then
                        python -c "import resize_right, easydict, tqdm" 2>/dev/null || pip install -q --no-deps resize-right easydict tqdm
                        python -c "import pkg_resources, torch.utils.cpp_extension" 2>/dev/null || pip install -q "setuptools<80"
                        bash scripts/fetch_third_party.sh dp2 dp2body; K="clear dp2body"
                      fi
                      python -W ignore scripts/eval_person_reid.py --found --data /tmp/cp --portal $P --gallery-portal $Q --reid-scale $S --keys $K --out $O/$TAG.json
                    fi ;;
  r0101a)           # free (2027-01-01-a, mock review 2027-01-01a): ChokePoint's second portal, a month after the first; the fine-tuned attacker on DeepPrivacy2; see scripts/analyze_0101a.py
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    L=/tmp/dl/lfw-funneled.tgz; ONE=0; [[ "$S" == "1" || "$S" == "1.0" ]] && ONE=1
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh; python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 4 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files; Q="P2E Still groundtruth P2E_S1 P2E_S2 P2E_S3 P2E_S4"; (( R == 0 )) && Q="$Q P1E P1E_S1 P1E_S2 P1E_S3 P1E_S4"
                      for f in $Q; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -sS -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    fi
                    case $R in
                      0) bash scripts/fetch_third_party.sh osnet
                         python scripts/eval_person_reid.py --data /tmp/cp --portal P2E --gallery-portal P1E --reid-scale $S --keys clear avghead_q25 blackbox_q25 gaussian_r70_p15 bgonly_q60 --out $O/$TAG.json ;;
                      1) python scripts/eval_fullframe.py --data /tmp/cp --portal P2E --lfw $L --reid-scale $S --detectors --keys avghead_q25 blackbox_q25 gaussian_r70_p15 clear --restore avghead_q25 gaussian_r70_p15 --max-minutes 300 --out $O/$TAG.json ;;
                      2) if (( ONE )); then K="pixelate_r7_p8 gaussian_r95_p15"; else K="gaussian_r110_p8 pixelate_r5_p8"; fi
                         python scripts/eval_fullframe.py --data /tmp/cp --portal P2E --lfw $L --reid-scale $S --detectors --keys $K --restore $K --max-minutes 300 --out $O/$TAG.json ;;
                      3|4) Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                         [ -s $Y ] || curl -fL --retry 5 --retry-delay 10 -o $Y https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
                         K=clear; (( R == 4 )) && K=avghead_q25
                         python scripts/eval_tracking.py --data /tmp/cp --portal P2E --reid-scale $S --key $K --max-minutes 300 --out $O/$TAG.json ;;
                      *) python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                         python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                         python -c "import resize_right, easydict, tqdm" 2>/dev/null || pip install -q --no-deps resize-right easydict tqdm
                         python -c "import pkg_resources, torch.utils.cpp_extension" 2>/dev/null || pip install -q "setuptools<80"
                         bash scripts/fetch_third_party.sh dp2
                         python -W ignore scripts/eval_finetuned_arcface.py --settings dp2face_q25@box dp2face@box --lfw $L --reid-scale $S --part $((R - 5)) --max-minutes 320 --out $O/$TAG.json ;;
                    esac ;;
  r31f|r31g)          # free (2026-12-31-f): the face attacks on DeepPrivacy2 whose worker processes hung in 31-d and 31-e; the faces are made by four separate programs
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    if (( R == 2 )); then
                      bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh; python scripts/make_average_face.py --lfw /tmp/dl/lfw-funneled.tgz --out /tmp/average_face.png
                      bash scripts/fetch_third_party.sh osnet; mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -sS -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      python scripts/eval_person_reid.py --data /tmp/cp --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --keys avghead_q25 blackbox_q25 flatbox_q25 --out $O/$TAG.json; exit $?
                    fi
                    KEY=dp2face_q25; (( R == 1 )) && KEY=dp2face
                    if [[ "$S" == "0.3" ]] && (( R == 1 )); then echo '{"method": "none"}' > $O/$TAG.json; exit 0; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/make_average_face.py --lfw /tmp/dl/lfw-funneled.tgz --out /tmp/average_face.png
                    python -c "import resize_right, easydict, tqdm" 2>/dev/null || pip install -q --no-deps resize-right easydict tqdm
                    python -c "import pkg_resources, torch.utils.cpp_extension" 2>/dev/null || pip install -q "setuptools<80"
                    bash scripts/fetch_third_party.sh dp2
                    A="--detectors --settings $KEY@box --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part 0 --shards /tmp/shards --out $O/$TAG.json"
                    PIDS=(); for k in 0 1 2 3; do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -W ignore scripts/eval_restorer.py $A --shard $k 4 & PIDS+=($!); done
                    for p in "${PIDS[@]}"; do wait $p || { echo "a shard failed"; exit 1; }; done
                    python -W ignore scripts/eval_restorer.py $A --max-minutes 100 ;;
  r31e)             # free (2026-12-31-e): DeepPrivacy2 on a face box with a margin of 25 % (R 0, 1), and the two GFPGAN jobs that failed in 31-c (R 2, 3); see scripts/analyze_31e.py
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    if [[ "$S" == "1" || "$S" == "1.0" ]] && (( R >= 2 )); then echo '{"method": "none"}' > $O/$TAG.json; exit 0; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/make_average_face.py --lfw /tmp/dl/lfw-funneled.tgz --out /tmp/average_face.png
                    if (( R >= 2 )); then
                      bash scripts/fetch_third_party.sh gfpgan; K=(x x gaussian_r20_p8 gaussian_r30_p8)
                      python scripts/eval_published_restorer.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --key ${K[$R]} --out $O/$TAG.json; exit $?
                    fi
                    python -c "import resize_right, easydict, tqdm" 2>/dev/null || pip install -q --no-deps resize-right easydict tqdm
                    python -c "import pkg_resources, torch.utils.cpp_extension" 2>/dev/null || pip install -q "setuptools<80"
                    bash scripts/fetch_third_party.sh dp2
                    if (( R == 0 )); then python -W ignore scripts/eval_restorer.py --detectors --settings dp2face_q25@box --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part 0 --max-minutes 165 --out $O/$TAG.json
                    else python -W ignore scripts/eval_context.py --keys dp2face_q25 --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --out $O/$TAG.json; fi ;;
  r31c)             # free (2026-12-31-c): does GFPGAN keep identity on faces it was made for? See scripts/analyze_31c.py
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh; bash scripts/fetch_third_party.sh gfpgan
                    K=(clear gaussian_r20_p8 gaussian_r30_p8)
                    python scripts/eval_published_restorer.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --key ${K[$R]} --out $O/$TAG.json ;;
  r31a|r31b)        # free (2026-12-31-a, mock review 2026-12-30h; r31b: its DeepPrivacy2 jobs again): published models: OSNet on what the mask leaves, GFPGAN as the restorer, DeepPrivacy2 as an anonymizer; see scripts/analyze_31a.py
                    # third-party code runs in this job: it gets neither the API key nor the checkout's git credentials
                    unset ANTHROPIC_API_KEY; git config --local --unset-all http.https://github.com/.extraheader || true
                    git config --local --get-regexp '^includeif' | awk '{print $1}' | xargs -r -n1 git config --local --unset-all || true
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    python -c "import resize_right, easydict, tqdm" 2>/dev/null || pip install -q --no-deps resize-right easydict tqdm
                    python -c "import pkg_resources, torch.utils.cpp_extension" 2>/dev/null || pip install -q "setuptools<80"
                    CP() { mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files; for f in "$@"; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -sS -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done; }
                    if [[ "$M" == r31b ]]; then R=$((R ? R + 5 : 1)); fi          # 0 ... 4 -> 1, 6, 7, 8, 9
                    case $R in
                      0) bash scripts/fetch_third_party.sh osnet; CP P1E groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4
                         python scripts/eval_person_reid.py --data /tmp/cp --lfw $L --reid-scale $S --keys clear avghead_q25 blackbox_q25 blackbox_q60 bgonly_q60 gaussian_r70_p15 --out $O/$TAG.json ;;
                      1) bash scripts/fetch_third_party.sh osnet dp2; CP P1E groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4
                         python scripts/eval_person_reid.py --data /tmp/cp --lfw $L --reid-scale $S --keys clear dp2face --out $O/$TAG.json ;;
                      2|3|4|5) bash scripts/fetch_third_party.sh gfpgan; K=(gaussian_r70_p15 gaussian_r50_p8 gaussian_r85_p15 pixelate_r7_p8)
                         python scripts/eval_published_restorer.py --lfw $L --reid-scale $S --key ${K[$((R - 2))]} --out $O/$TAG.json ;;
                      6) bash scripts/fetch_third_party.sh dp2
                         python scripts/eval_restorer.py --detectors --settings dp2face@box --lfw $L --reid-scale $S --part 0 --max-minutes 160 --out $O/$TAG.json ;;
                      7) bash scripts/fetch_third_party.sh dp2
                         python scripts/eval_context.py --keys dp2face --lfw $L --reid-scale $S --out $O/$TAG.json ;;
                      8|9) bash scripts/fetch_third_party.sh dp2; CP groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4
                         Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                         [ -s $Y ] || curl -fL --retry 5 --retry-delay 10 -o $Y https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
                         python scripts/eval_tracking.py --data /tmp/cp --reid-scale $S --key dp2face --part $((R - 8)) --parts 2 --max-minutes 160 --out $O/$TAG.json ;;
                    esac ;;
  r30i)             # free (2026-12-30-i, mock review 2026-12-30f): aligned crops where the older crop decided a cap; tracking and counting; see scripts/analyze_30i.py
                    ONE=0; [[ "$S" == "1" || "$S" == "1.0" ]] && ONE=1
                    if (( ONE && R == 9 )); then echo '{"method": "none", "results": []}' > $O/$TAG.json; exit 0; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python -c "import av" 2>/dev/null || pip install -q av
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 6 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      Y=models/object_detection_yolox_2022nov.onnx; mkdir -p models
                      [ -s $Y ] || curl -fL --retry 5 --retry-delay 10 -o $Y https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
                      K=(clear avghead_q25 blackbox_q25 gaussian_r70_p15 gaussian_r110_p8 pixelate_r5_p8 pixelate_r7_p8)
                      python scripts/eval_tracking.py --data /tmp/cp --reid-scale $S --key ${K[$R]} --out $O/$TAG.json
                    elif (( ONE || R == 9 )); then
                      if (( ONE )); then X=(pixelate_r5_p0@box pixelate_r5_p8@box); else X=(- - pixelate_r5_p8@box); fi
                      python scripts/eval_restorer.py --detectors --settings ${X[$((R - 7))]} --lfw $L --reid-scale $S --part 0 --max-minutes 140 --out $O/$TAG.json
                    else
                      python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                      python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                      python scripts/eval_finetuned_arcface.py --settings gaussian_r70_p15@h33@box pixelate_r6_p8@h33@box --lfw $L --reid-scale $S --part $((R - 7)) --out $O/$TAG.json
                    fi ;;
  r30h)             # free (2026-12-30-h, mock review 2026-12-30e): H.264 completed, the setting nearest the bar restored, the portal people alone; see scripts/analyze_30h.py
                    ONE=0; [[ "$S" == "1" || "$S" == "1.0" ]] && ONE=1
                    # 0 nearest the bar; 1-7 H.264, restorer; 8-9 H.264, fine-tuned (29 px); 10-13 video
                    if (( ONE && (R == 8 || R == 9) )); then echo '{"method": "finetuned_arcface", "results": []}' > $O/$TAG.json; exit 0; fi
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    L=/tmp/dl/lfw-funneled.tgz
                    python -c "import av" 2>/dev/null || pip install -q av
                    python scripts/make_average_face.py --lfw $L --out /tmp/average_face.png
                    if (( R <= 7 )); then
                      python scripts/eval_restorer.py --detectors --settings gaussian_r85_p15@box gaussian_r70_p15@h33@box pixelate_r7_p8@h33@box pixelate_r6_p8@h33@box \
                        gaussian_r70_p15@h23@box pixelate_r7_p8@h23@box pixelate_r6_p8@h23@box clear@h33 --lfw $L --reid-scale $S --part $R --max-minutes 140 --out $O/$TAG.json
                    elif (( R <= 9 )); then
                      python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                      python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                      python scripts/eval_finetuned_arcface.py --settings gaussian_r70_p15@h33 pixelate_r6_p8@h33 --lfw $L --reid-scale $S --part $((R - 8)) --out $O/$TAG.json
                    else
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in P1E Still groundtruth P1E_S1 P1E_S2 P1E_S3 P1E_S4; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 8 --retry-delay 30 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      if (( ONE )); then K=(gaussian_r70_p15 gaussian_r95_p15 gaussian_r100_p15 avghead_q25); else K=(gaussian_r110_p8 gaussian_r120_p8 pixelate_r5_p8 avghead_q25); fi
                      X=${K[$((R - 10))]}
                      python scripts/eval_fullframe.py --data /tmp/cp --lfw $L --reid-scale $S --detectors --face-only --keys $X --restore $X --out $O/$TAG.json
                    fi ;;
  restorer_opts)    # free (2026-12-29-f): the restoring attacker after compression, with other seeds, with the linear head's own people, on published defaults
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_restorer.py --settings gaussian_r70_p15@j75 pixelate_r7_p8@j75 pixelate_r6_p8@j75 gaussian_r70_p15@j50 pixelate_r7_p8@j50 pixelate_r6_p8@j50 \
                      gaussian_r70_p15@fold pixelate_r7_p8@fold deface dppix pixelate_r4_p0 gaussian_r100_p8 gaussian_r70_p15@s1 pixelate_r7_p8@s1 gaussian_r70_p15@s2 pixelate_r7_p8@s2 \
                      --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  chokepoint_restore) # free (2026-12-29-f): the restoring attacker on surveillance video; repeats 4+ write an empty result
                    if (( R >= 4 )); then echo '{"method": "chokepoint_restore", "results": []}' > $O/$TAG.json; else
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S \
                      --recognizers arcface --restore gaussian_r50_p8 gaussian_r70_p15 pixelate_r7_p8 solid --part $R --parts 4 --out $O/$TAG.json; fi ;;
  restorer_more)    # free (2026-12-29-e): the restoring attacker on a solid-mask control and the remaining candidate settings
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_restorer.py --settings solid pixelate_r5_p0 pixelate_r7_p15 pixelate_r6_p15 gaussian_r95_p15 gaussian_r95_p8 pixelate_r5_p8 pixelate_r10_p0 pixelate_r12_p0 \
                      --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  restorer)         # free (2026-12-29-d): a U-Net trained on untested people restores the face, then ArcFace; repeat r = setting r
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_restorer.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  finetuned_facenet_coarse) # free (2026-12-29-d): finetuned_attacker (FaceNet) on settings of 29-c; repeats 2+ write an empty result
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_finetuned_attacker.py --settings pixelate_r6_p8 pixelate_r6_p15 --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  chokepoint_opacity) # free (2026-12-29-d): the semi-transparent masks of 29-b on surveillance video, three recognizers
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                    for f in P1E Still; do [ -s /tmp/cp/$f.tar.xz ] || curl -fL --retry 5 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                    python scripts/eval_chokepoint.py --faces /tmp/cp/P1E.tar.xz --stills /tmp/cp/Still.tar.xz --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S \
                      --opacity --part $R --parts 5 --out $O/$TAG.json ;;
  finetuned_coarse) # free (2026-12-29-c): finetuned_arcface on settings just under the cap; repeat r = setting r
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                    python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                    python scripts/eval_finetuned_arcface.py --settings pixelate_r6_p8 pixelate_r6_p15 pixelate_r5_p0 gaussian_r85_p0 gaussian_r90_p8 --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  opacity_jpeg)     # free (2026-12-29-c): the semi-transparent masks of 29-b after JPEG compression of the frame
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --opacity --jpeg --part $R --parts 5 --out $O/$TAG.json ;;
  finetuned_solid)  # free (2026-12-29-b, mock review 4): finetuned_arcface on the solid mask; repeat 0 does the work, the others write an empty result
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                    python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                    python scripts/eval_finetuned_arcface.py --settings solid --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  opacity_grid)     # free (2026-12-29-b, mock review 4): semi-transparent masks, as blended and as an attacker who knows the opacity inverts them
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_scaled.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --opacity --part $R --parts 5 --out $O/$TAG.json ;;
  finetuned_arcface) # free (2026-12-29-a, mock review 3 P2'): ArcFace (buffalo_l, converted with onnx2torch) fine-tuned from its fourth stage up, as 25-b; repeat r = setting r
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python -c "import onnx" 2>/dev/null || pip install -q "onnx==1.24.0"
                    python -c "import onnx2torch" 2>/dev/null || pip install -q --no-deps "onnx2torch==1.5.15"
                    python scripts/eval_finetuned_arcface.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  finetuned_attacker) # free (2026-12-25-b): FaceNet fine-tuned from repeat_2 up on anonymized + clear photos of one fold, identifies the other; repeat r = setting r
                    bash scripts/fetch_heldout.sh; bash scripts/fetch_scaled.sh
                    python scripts/eval_finetuned_attacker.py --lfw /tmp/dl/lfw-funneled.tgz --reid-scale $S --part $R --out $O/$TAG.json ;;
  chokepoint_probe) # free: archive layout of the candidate second dataset (CC BY-NC 4.0); one job does the work
                    if [[ "$S" == "1" || "$S" == "1.0" ]] && (( R == 0 )); then
                      mkdir -p /tmp/cp; Z=https://zenodo.org/records/815657/files
                      for f in groundtruth P1E Still P1E_S1; do curl -fL --retry 3 --retry-delay 20 -o /tmp/cp/$f.tar.xz "$Z/$f.tar.xz?download=1"; done
                      python scripts/probe_chokepoint.py /tmp/cp/*.tar.xz --out $O/$TAG.json
                    else echo '{"method": "chokepoint_probe", "skipped": true}' > $O/$TAG.json; fi ;;
  random_matched_trained|tpe_trained|tpe_nohaar_trained|lhs_trained)  # free: the same searches scored by the trained attacker
                    bash scripts/fetch_heldout.sh
                    python scripts/search_baselines.py --method ${M%_trained} --attacker trained --evals $EVALS --seed $SEED $G $START --out $O/$TAG.json ;;
  tpe_seeded_capped_trained|bisect_capped_trained)  # free (2026-12-21-a, review S3): maximize utility under a re-ID cap (plan key "cap", default 0.10), trained attacker
                    bash scripts/fetch_heldout.sh
                    CAP=$(python -c "import json;print(json.load(open('experiments/plan.json')).get('cap',0.10))")
                    python scripts/search_baselines.py --method ${M%_capped_trained} --objective capped --cap $CAP --attacker trained --evals $EVALS --seed $SEED $G $START --out $O/$TAG.json ;;
  opro_explore_trained)  # LLM; queued until the budget allows
                    bash scripts/fetch_heldout.sh
                    PRIVGRAD_MAX_USD=${PRIVGRAD_MAX_USD_OPRO:-0.065} python scripts/opro_search.py --attacker trained --iterations $EVALS $G --temperature $TEMP --dedup 2 --explore 3 --name opro_explore_trained $START --out $O/$TAG.json ;;
  random_matched|tpe|tpe_nohaar|lhs|sweep|bisect|tpe_seeded) python scripts/search_baselines.py --method $M --evals $EVALS --seed $SEED $G $START --out $O/$TAG.json ;;
  *) echo "unknown method $M"; exit 2 ;;
esac
test -f $O/$TAG.json
