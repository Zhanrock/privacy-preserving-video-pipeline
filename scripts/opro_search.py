"""
opro_search.py -- ablation: a plain LLM proposer, no textual-gradient step
=========================================================================
Called by experiments/run_one.sh (method "opro").

Why it exists: textgrad_compact beat random search in run 2026-12-12-b, but
that does not show the textual gradient matters. Each textgrad_compact step is
three LLM calls (evaluate the loss, back-propagate a critique, apply it). This
script makes one call per step in the style of OPRO (Yang et al., "Large
Language Models as Optimizers", ICLR 2024): the model sees the same objective,
the same allowed values and the same full score history (sorted worst to
best, as in OPRO's meta-prompt) and directly proposes the next configuration.
Same model, temperature, initial config, evaluation budget and scoring path.
If this matches textgrad_compact, the paper's claim is about LLM-guided
search with score feedback, not about textual gradients.

Usage:
    python scripts/opro_search.py --reid-gallery data/reid_gallery \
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

import search_space as sp  # noqa: E402
import textgrad_compact as tgc  # noqa: E402
import textgrad_pipeline_v2 as tgp  # noqa: E402

TITLE = "Privacy-Preserving Video Analytics Pipeline Configuration"

PROMPT = """You are tuning the settings of a face-anonymization pipeline for video analytics.
Objective: maximize privacy x utility (both 0-1).
- privacy: 1 - normalized accuracy of a face re-identification attacker (ArcFace with landmark
  alignment) against the anonymized faces, end to end: faces the detector misses stay clear.
  Higher detector recall and stronger anonymization both raise it.
- utility: fraction of anonymized faces that a standard detector can still find, so counting and
  tracking keep working. Anonymization that is too strong destroys it.
The two pull against each other; the goal is the setting that keeps both high.

{space}

Every configuration evaluated so far, sorted from lowest to highest privacy x utility:
{history}

Propose one new configuration, different from every one above, that you expect to reach a
higher privacy x utility than all of them. Output only the configuration block, the title line
followed by the five setting lines, in exactly this format and wording:

{example}"""


def extract_block(reply: str) -> str:
    """The config block from the reply: from the title line on, at most 6 lines."""
    i = reply.find(TITLE)
    lines = (reply[i:] if i >= 0 else reply).strip().strip("`").strip().splitlines()
    return "\n".join(l.strip() for l in lines[:6]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--sample-size", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="opro", help="method name in the result (e.g. opro_t1 for T = 1.0)")
    ap.add_argument("--start-seed", type=int, default=None,
                    help="start from search_space.start_point(seed) instead of the shared INITIAL")
    ap.add_argument("--dedup", type=int, default=0,
                    help="if a proposal repeats an evaluated config, say so and re-ask up to this many times "
                         "before spending the evaluation (variant opro_dedup; same rule as textgrad_compact_dedup)")
    args = ap.parse_args()
    start = tgc.INITIAL if args.start_seed is None else sp.text(sp.start_point(args.start_seed))

    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set")
    engine = tgp._make_claude_engine(args.model, args.temperature)
    reid = ReIDEvaluator(args.reid_gallery, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                         scale=args.reid_scale, oracle=False)
    sample = tgp._load_grounding_sample(args.sample_size, 42)

    results = {"method": args.name, "reid_scale": args.reid_scale, "model": args.model,
               "temperature": args.temperature, "sample_size": args.sample_size, "iterations": []}
    m = tgp.measure_real_performance(start, sample, reid=reid)  # initial, = random's iteration 0
    results["start_seed"] = args.start_seed
    results["initial"] = {k: v for k, v in m.items() if k not in ("spec", "reid")}
    history = [m]
    for i in range(args.iterations):
        t0 = time.time()
        ranked = sorted(history, key=lambda h: h["privacy_score"] * h["utility_score"])
        lines = "\n".join(
            f"- {tgc.describe(h['spec'])}: privacy {h['privacy_score']:.2f}, utility {h['utility_score']:.2f}, "
            f"P x U {h['privacy_score'] * h['utility_score']:.2f}, detector recall {h['recall']:.2f}, "
            f"attacker accuracy {(h['reid'] or {}).get('attack_acc', float('nan')):.2f}"
            for h in ranked)
        # The format example stays the shared INITIAL text: it only shows the wording, and keeping
        # it fixed means a random start changes the history, not the template.
        prompt = PROMPT.format(space=tgc.SPACE, history=lines, example=tgc.INITIAL.strip())
        note, retries = "", 0
        while True:
            reply = engine._create(prompt + note,
                                   system_prompt="You are an optimizer. Reply with the configuration block only.",
                                   max_tokens=400)
            config = extract_block(reply)
            if retries >= args.dedup:
                break
            k_dup = tgc.repeat_of(tgp.parse_config_to_detector_spec(config), history)
            if k_dup is None:
                break
            retries += 1
            h = history[k_dup]
            note = (f"\n\nYour previous answer was:\n{config}\nThat configuration was already evaluated "
                    f"(P x U {h['privacy_score'] * h['utility_score']:.2f}); evaluating it again would waste "
                    f"the budget. Propose a configuration that differs from every one listed above.\n\n")
        m = tgp.measure_real_performance(config, sample, reid=reid)
        history.append(m)
        results["iterations"].append({
            "iteration": i + 1, "duration_seconds": round(time.time() - t0, 2), "reply": reply,
            "config": config, "measured": {k: v for k, v in m.items() if k not in ("spec", "reid")},
            "reid": m["reid"], "detector_spec": m["spec"], "dedup_retries": retries,
        })
        print(f"iter {i + 1}: {tgc.describe(m['spec'])} privacy={m['privacy_score']:.3f} "
              f"utility={m['utility_score']:.3f} api=${tgp.USAGE['usd']:.3f}", flush=True)
    results["api_usage"] = dict(tgp.USAGE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
