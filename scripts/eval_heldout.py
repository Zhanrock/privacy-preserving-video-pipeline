"""
eval_heldout.py -- do the tuned settings hold on data the search never saw?
===========================================================================
Called by experiments/run_one.sh (method "heldout"). No LLM calls.

Every search was scored on the same 40-image WIDER FACE sample and the same 100
LFW identities, so its best configuration may be fitted to them. This re-scores
the best configuration of every committed search of repeat --rep (each method,
both face scales, each run in --runs) with the identical scoring path on
  - WIDER FACE val images that are not in the tuning sample, and
  - the next 100 LFW identities (scripts/fetch_heldout.sh).
"best" is picked on the tuning score only, start included, as in the paper.
Repeat 0 also scores two fixed settings for reference.

Usage:
    python scripts/eval_heldout.py --rep 0 --runs results/2026-12-14-b results/2026-12-15-a \
        --gallery data/reid_gallery_heldout --out out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import search_space as sp  # noqa: E402
import textgrad_pipeline_v2 as tgp  # noqa: E402

TUNING_SAMPLE, TUNING_SEED = 40, 42           # what every search used
FIXED = {"fixed_pixelate25px": {"det": "yunet", "conf": 0.5, "pad": 15, "form": "pixelate_absolute", "strength": 25},
         "fixed_gaussian45px": {"det": "yunet", "conf": 0.5, "pad": 15, "form": "gaussian_absolute", "strength": 45}}


def pu(m: dict) -> float:
    return m["privacy_score"] * m["utility_score"]


def best_config(run: dict):
    """(config text, tuning scores, evaluation index) of the best evaluation; 0 = the start."""
    cands = [(sp.text(sp.start_point(run["start_seed"])), run["initial"], 0)]
    cands += [(it["config"], it["measured"], it["iteration"]) for it in run["iterations"]]
    return max(cands, key=lambda c: pu(c[1]))


def heldout_entries(n: int):
    """n-ish WIDER val images (equal per event category), none of them in the tuning sample."""
    used = {str(p) for p, _ in tgp._load_grounding_sample(TUNING_SAMPLE, TUNING_SEED)}
    out = [e for e in tgp._load_grounding_sample(n, TUNING_SEED + 1) if str(e[0]) not in used]
    assert not used & {str(p) for p, _ in out}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--gallery", type=Path, required=True)
    ap.add_argument("--images", type=int, default=244)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    tuning_ids = {p.name for p in (REPO_ROOT / "data" / "reid_gallery").iterdir() if p.is_dir()}
    ids = {p.name for p in args.gallery.iterdir() if p.is_dir()}
    assert ids and not ids & tuning_ids, "held-out identities overlap the tuning gallery"
    sample = heldout_entries(args.images)
    res = {"method": "heldout", "rep": args.rep, "n_images": len(sample), "n_identities": len(ids), "results": []}
    for scale, tag in ((1.0, "1"), (0.3, "0.3")):
        reid = ReIDEvaluator(args.gallery, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                             scale=scale, oracle=False)
        todo = []
        for run_dir in args.runs:
            for f in sorted(run_dir.glob(f"*_x{tag}_r{args.rep}.json")):
                r = json.loads(f.read_text())
                if "iterations" in r and r.get("start_seed") is not None:
                    todo.append((run_dir.name, r["method"], *best_config(r)))
        if args.rep == 0:
            todo += [(None, name, sp.text(p), None, None) for name, p in FIXED.items()]
        for run_id, method, config, tuned, it in todo:
            m = tgp.measure_real_performance(config, sample, reid=reid)
            res["results"].append({
                "run": run_id, "method": method, "scale": scale, "config": config, "best_iteration": it,
                "tuning": tuned and {k: tuned[k] for k in ("privacy_score", "utility_score", "recall")},
                "heldout": {k: m[k] for k in ("privacy_score", "utility_score", "recall", "images_tested")},
                "reid": m["reid"], "detector_spec": m["spec"]})
            print(f"{run_id} {method} x{tag}: tuning {pu(tuned) if tuned else float('nan'):.3f} "
                  f"held-out {pu(m):.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
