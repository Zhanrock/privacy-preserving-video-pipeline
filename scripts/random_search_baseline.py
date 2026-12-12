"""
random_search_baseline.py -- budget-matched random search, the baseline for the TextGrad loop
=============================================================================================
Called by notebooks/privgrad_kaggle.ipynb (and by hand); rerun whenever the
TextGrad loop is rerun, with the same --evals, --sample-size and --reid-scale.

Samples pipeline configs uniformly from the same knobs TextGrad can set
(detector, confidence, padding, blur method and strength, absolute or relative),
writes each one as config text and scores it with
textgrad_pipeline_v2.measure_real_performance -- the identical parser, WiderFace
sample and re-ID attacker the loop uses. So "TextGrad vs random search" differs
only in how the next config is chosen.

Usage:
    python scripts/random_search_baseline.py --reid-gallery data/reid_gallery \
        --evals 10 --seed 0 --reid-scale 1.0 --out outputs/random_s0_x1.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import textgrad_pipeline_v2 as tgp  # noqa: E402

DETECTORS = {"haar_cascade": "Haar Cascade", "yunet": "YuNet", "retinaface": "RetinaFace"}
CONF = [0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]
PADDING = [0, 5, 10, 15, 20, 30]
STRENGTHS = (
    [("gaussian", "absolute", k) for k in (15, 31, 45, 75, 101, 151)]
    + [("gaussian", "relative", p) for p in (30, 50, 75, 100)]
    + [("pixelate", "absolute", b) for b in (8, 12, 16, 25)]
    + [("pixelate", "relative", n) for n in (3, 4, 6, 8, 12)]
    + [("solid", "absolute", 0)]
)


def config_text(det: str, conf: float, pad: int, method: str, mode: str, strength: float) -> str:
    """Config text in the wording parse_config_to_detector_spec reads."""
    lines = [
        "Privacy-Preserving Video Analytics Pipeline Configuration",
        f"Detection Model: {DETECTORS[det]}",
        f"Detection confidence threshold: {conf}",
        f"Padding around detected face: {pad}px",
        f"Blur method: {method}",
    ]
    if method == "gaussian" and mode == "absolute":
        lines.append(f"Blur strength: Gaussian kernel size = {int(strength)}")
    elif method == "gaussian":
        lines.append(f"Blur strength: kernel {int(strength)}% of face width")
    elif method == "pixelate" and mode == "absolute":
        lines.append(f"Block size: {int(strength)} px")
    elif method == "pixelate":
        lines.append(f"Blur strength: {int(strength)} blocks across the face")
    return "\n".join(lines) + "\n"


def sample_configs(n: int, seed: int) -> list:
    rng = random.Random(seed)
    return [
        (rng.choice(list(DETECTORS)), rng.choice(CONF), rng.choice(PADDING), *rng.choice(STRENGTHS))
        for _ in range(n)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-size", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    reid = ReIDEvaluator(args.reid_gallery, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                         scale=args.reid_scale, oracle=False)
    sample = tgp._load_grounding_sample(args.sample_size, 42)  # same sample as the loop

    results = {"method": "random_search", "seed": args.seed, "reid_scale": args.reid_scale,
               "sample_size": args.sample_size, "iterations": []}
    texts = [("initial", tgp.INITIAL_PIPELINE_CONFIG)] + [
        (f"rand{i + 1}", config_text(*c)) for i, c in enumerate(sample_configs(args.evals, args.seed))
    ]
    for i, (name, text) in enumerate(texts):
        t0 = time.time()
        m = tgp.measure_real_performance(text, sample, reid=reid)
        results["iterations"].append({
            "iteration": i, "name": name, "duration_seconds": round(time.time() - t0, 2),
            "measured": {k: v for k, v in m.items() if k not in ("spec", "reid")},
            "reid": m["reid"], "detector_spec": m["spec"],
        })
        print(f"{name}: privacy={m['privacy_score']:.3f} utility={m['utility_score']:.3f} "
              f"spec={m['spec']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
