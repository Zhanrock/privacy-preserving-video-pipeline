"""
analyze_29c.py -- pre-registered analysis for 2026-12-29-c (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_29c.py results
PRIMARY 1 (29 px, pixelate_r6_p8, ArcFace fine-tuned as in 29-a, ft_both): U >= 0.50 and a <= 0.12 -> "a useful setting
  under the cap holds against a fine-tuned ArcFace"; a > 0.20 -> "defeated"; otherwise no claim.
PRIMARY 2 (per size, 90 % mask, JPEG quality 75, inverted view; a = better of plain and trained, ArcFace; U on the
  released frame): a > 0.20 -> "compression does not protect the 90 % mask"; U >= 0.50 and a <= 0.12 -> "useful under
  the cap once compressed"; otherwise no claim.
Reported whatever they show: every setting, size, gallery variant, quality and recognizer.
"""
import glob
import json
import sys

from analyze_26a import load
from analyze_29b import best


def primary_coarse(a, U):
    if U >= 0.50 and a <= 0.12:
        return "a useful setting under the cap holds against a fine-tuned ArcFace"
    if a > 0.20:
        return "defeated"
    return "no claim"


def primary_jpeg(a, U):
    if a > 0.20:
        return "compression does not protect the 90 % mask"
    if U >= 0.50 and a <= 0.12:
        return "useful under the cap once compressed"
    return "no claim"


def main(root="results"):
    for sc in (1, 0.3):
        print(f"\n## scale {sc}")
        for f in sorted(glob.glob(f"{root}/2026-12-29-c/finetuned_coarse_x{sc:g}*_r*.json")):
            x = json.load(open(f))
            v = {k: round(y["acc"], 4) for k, y in x["finetuned"].items()}
            print(f"{x['setting']:18s} U {x['utility']:.3f} plain {x['frozen_arcface']['raw_clear_half']['acc']:.3f} "
                  f"linear {x['frozen_arcface']['trained']['acc']:.3f} {v} complete {x['complete']}")
            if sc == 0.3 and x["setting"] == "pixelate_r6_p8":
                print("PRIMARY 1 ->", primary_coarse(x["finetuned"]["ft_both"]["acc"], x["utility"]))
        R, _ = load(f"{root}/2026-12-29-c/opacity_jpeg_x{sc:g}*_r*.json")
        for k, r in sorted(R.items()):
            print(f"{k:24s} U {r['utility']:.3f}  " + "  ".join(
                f"{rec}: plain {y['raw_clear_half']['acc']:.3f} trained {y['trained']['acc']:.3f}" for rec, y in r["recognizers"].items()))
        if "opacity_90_p8_j75" in R and "opacity_90_p8_j75_inv" in R:
            a, U = best(R["opacity_90_p8_j75_inv"]), R["opacity_90_p8_j75"]["utility"]
            print(f"PRIMARY 2 ({sc}): U {U:.3f}, a {a:.3f} -> {primary_jpeg(a, U)}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
