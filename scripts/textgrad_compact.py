"""
textgrad_compact.py -- TextGrad loop over the anonymizer's knobs only
=====================================================================
Called by experiments/run_one.sh (method "textgrad_compact"); rerun with the
same budget as random_search_baseline.py.

Why it exists: run 2026-12-12-a showed the original loop
(textgrad_pipeline_v2.py --optimize) losing to random search. Its variable was
the whole pipeline description and its loss was a GDPR-auditor critique, so the
LLM rewrote the config into pages of compliance YAML and the parser picked
stray numbers out of it. Here the variable is a fixed 5-line block (the same
wording random search writes), the loss states one objective -- maximize
privacy x utility -- and shows every configuration tried so far with its
measured scores. Scoring is the identical measure_real_performance path.

Usage:
    python scripts/textgrad_compact.py --reid-gallery data/reid_gallery \
        --iterations 10 --reid-scale 1.0 --temperature 0.7 --out out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import random_search_baseline as rsb  # noqa: E402
import search_space as sp  # noqa: E402
import textgrad_pipeline_v2 as tgp  # noqa: E402

INITIAL = rsb.config_text("haar_cascade", 0.6, 10, "gaussian", "absolute", 31)

SPACE = """Allowed values:
- Detection Model: Haar Cascade | YuNet | RetinaFace
- Detection confidence threshold: a number between 0.3 and 0.9
- Padding around detected face: 0 to 30 px
- Blur method: gaussian | pixelate | solid
- Blur strength, one line, one of:
    "Blur strength: Gaussian kernel size = K"   (gaussian, K odd, 3-151 px)
    "Blur strength: kernel P% of face width"    (gaussian, P 10-150)
    "Block size: B px"                          (pixelate, B 2-40)
    "Blur strength: N blocks across the face"   (pixelate, N 2-16)
  (solid needs no strength line)"""

CONSTRAINTS = [
    "Output only the configuration block: the title line followed by the five setting "
    "lines, in the same order and wording as the current variable. No other text.",
    "Every value must be one of the allowed values listed in the role description.",
]

OBJECTIVE = """You are evaluating the settings of a face-anonymization pipeline for video analytics.
Objective: maximize privacy x utility (both 0-1).
- privacy: 1 - normalized accuracy of a face re-identification attacker (ArcFace with landmark
  alignment) against the anonymized faces, end to end: faces the detector misses stay clear.
  Higher detector recall and stronger anonymization both raise it.
- utility: fraction of anonymized faces that a standard detector can still find, so counting and
  tracking keep working. Anonymization that is too strong destroys it.
The two pull against each other; the goal is the setting that keeps both high.

{space}

Every configuration evaluated so far (most recent last):
{history}

The variable is the most recent configuration. Explain briefly, from the numbers above, what
limits its privacy x utility and which concrete setting values to try next. Do not repeat a
configuration that was already evaluated."""


def describe(spec: dict) -> str:
    s = f"{spec['detector_type']}, conf {spec['conf_threshold']}, pad {spec['padding']}px, {spec['blur_method']}"
    if spec["blur_method"] != "solid":
        unit = {"absolute": "px", "relative": " blocks/face" if spec["blur_method"] == "pixelate" else "% of face"}
        s += f" {spec['blur_strength']:g}{unit[spec['blur_mode']]}"
    return s


SPEC_KEYS = ("detector_type", "conf_threshold", "padding", "blur_method", "blur_strength", "blur_mode")


def repeat_of(spec: dict, history: list):
    """Index of the evaluated config with exactly this spec, or None. Solid fill ignores strength."""
    keys = SPEC_KEYS if spec["blur_method"] != "solid" else SPEC_KEYS[:4]
    for k, h in enumerate(history):
        if all(h["spec"].get(x) == spec.get(x) for x in keys):
            return k
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--sample-size", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dedup", type=int, default=0,
                    help="if a proposal repeats an evaluated config, say so and re-ask up to this many "
                         "times before spending the evaluation (variant textgrad_compact_dedup)")
    ap.add_argument("--start-seed", type=int, default=None,
                    help="start from search_space.start_point(seed) instead of the shared INITIAL")
    args = ap.parse_args()
    start = INITIAL if args.start_seed is None else sp.text(sp.start_point(args.start_seed))

    import textgrad as tg
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set")
    engine = tgp._make_claude_engine(args.model, args.temperature)
    tg.set_backward_engine(engine, override=True)

    reid = ReIDEvaluator(args.reid_gallery, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                         scale=args.reid_scale, oracle=False)
    sample = tgp._load_grounding_sample(args.sample_size, 42)

    var = tg.Variable(start, requires_grad=True,
                      role_description="settings block of a face-anonymization pipeline. " + SPACE)
    opt = tg.TGD(parameters=[var], constraints=CONSTRAINTS)

    results = {"method": "textgrad_compact_dedup" if args.dedup else "textgrad_compact", "reid_scale": args.reid_scale, "model": args.model,
               "temperature": args.temperature, "sample_size": args.sample_size, "iterations": []}
    history = []
    m = tgp.measure_real_performance(var.value, sample, reid=reid)  # initial, = random's iteration 0
    history.append(m)
    results["start_seed"] = args.start_seed
    results["initial"] = {k: v for k, v in m.items() if k not in ("spec", "reid")}
    for i in range(args.iterations):
        t0 = time.time()
        lines = "\n".join(
            f"{k}. {describe(h['spec'])}: privacy {h['privacy_score']:.2f}, utility {h['utility_score']:.2f}, "
            f"P x U {h['privacy_score'] * h['utility_score']:.2f}, detector recall {h['recall']:.2f}, "
            f"attacker accuracy {(h['reid'] or {}).get('attack_acc', float('nan')):.2f}"
            for k, h in enumerate(history))
        note, retries = "", 0
        while True:
            loss = tg.TextLoss(eval_system_prompt=OBJECTIVE.format(space=SPACE, history=lines) + note,
                               engine=engine)(var)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if retries >= args.dedup:
                break
            k_dup = repeat_of(tgp.parse_config_to_detector_spec(var.value), history)
            if k_dup is None:
                break
            retries += 1
            h = history[k_dup]
            note = (f"\n\nThe variable is a new proposal, NOT yet evaluated, and it is an exact repeat of "
                    f"configuration {k_dup} above (P x U {h['privacy_score'] * h['utility_score']:.2f}). "
                    f"Evaluating it again would waste the budget. Say which different setting values to "
                    f"try instead; every proposal must differ from all configurations listed above.")
        m = tgp.measure_real_performance(var.value, sample, reid=reid)
        history.append(m)
        results["iterations"].append({
            "iteration": i + 1, "duration_seconds": round(time.time() - t0, 2),
            "config": var.value, "measured": {k: v for k, v in m.items() if k not in ("spec", "reid")},
            "reid": m["reid"], "detector_spec": m["spec"], "dedup_retries": retries,
        })
        print(f"iter {i + 1}: {describe(m['spec'])} privacy={m['privacy_score']:.3f} "
              f"utility={m['utility_score']:.3f} api=${tgp.USAGE['usd']:.3f}", flush=True)
    results["final_config"] = var.value
    results["api_usage"] = dict(tgp.USAGE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
