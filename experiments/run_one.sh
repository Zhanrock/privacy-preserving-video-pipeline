#!/usr/bin/env bash
# run_one.sh <method> <scale> <rep> <outdir> -- one cell of experiments/plan.json
# Called by .github/workflows/experiments.yml (run job). Lives on the request
# branch, so new methods need no change to the workflow on main.
set -euo pipefail
M=$1; S=$2; R=$3; O=$4
read EVALS SAMPLE TEMP < <(python -c "import json;p=json.load(open('experiments/plan.json'));print(p['evals'],p['sample_size'],p.get('temperature',0.7))")
TAG=${M}_x${S}_r${R}
G="--reid-gallery data/reid_gallery --reid-scale $S --sample-size $SAMPLE"
case $M in
  random)           python scripts/random_search_baseline.py $G --evals $EVALS --seed $R --out $O/$TAG.json ;;
  textgrad)         python scripts/textgrad_pipeline_v2.py --optimize --iterations $EVALS $G --temperature $TEMP --out $O/$TAG.json ;;
  textgrad_compact) python scripts/textgrad_compact.py --iterations $EVALS $G --temperature $TEMP --out $O/$TAG.json ;;
  textgrad_compact_dedup) python scripts/textgrad_compact.py --iterations $EVALS $G --temperature $TEMP --dedup 2 --out $O/$TAG.json ;;
  opro)             python scripts/opro_search.py --iterations $EVALS $G --temperature $TEMP --out $O/$TAG.json ;;
  opro_t1)          python scripts/opro_search.py --iterations $EVALS $G --temperature 1.0 --name opro_t1 --out $O/$TAG.json ;;
  random_matched|tpe) python scripts/search_baselines.py --method $M --evals $EVALS --seed $R $G --out $O/$TAG.json ;;
  *) echo "unknown method $M"; exit 2 ;;
esac
test -f $O/$TAG.json
