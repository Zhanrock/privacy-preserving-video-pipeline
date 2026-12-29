"""
analyze_29b.py -- pre-registered analysis for 2026-12-29-b (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_29b.py results
U = re-detection by YuNet of the face as released (never of the inverted image). a = the better of the plain attacker on
the half gallery (raw_clear_half) and the trained linear head (trained), ArcFace, 840-person galleries.
PRIMARY 1 (per size; 90 % opacity, padding 8; the attacker inverts the known opacity, key opacity_90_p8_inv):
  U >= 0.50 and a <= 0.12 -> "a 90 % mask is useful under the cap even against an attacker who inverts it";
  a > 0.20 -> "an attacker who knows the opacity defeats the 90 % mask"; otherwise no claim.
PRIMARY 2 (per size; solid mask; ArcFace fine-tuned as in 29-a, ft_both):
  a <= 0.05 -> "the solid mask holds against a fine-tuned attacker"; a > 0.10 -> "it does not hold"; otherwise no claim.
Reported whatever they show: 80, 95 and 98 %, both views, FaceNet, SFace, matched gallery, ft_clear and ft_matched.
Sanity (asserted): clear and solid equal 21-b (U within 0.002, ArcFace trained within 0.005).
"""
import glob
import json
import sys

from analyze_26a import load


def best(r, rec="arcface"):
    x = r["recognizers"][rec]
    return max(x["raw_clear_half"]["acc"], x["trained"]["acc"])


def primary_opacity(a, U):
    if U >= 0.50 and a <= 0.12:
        return "a 90 % mask is useful under the cap even against an attacker who inverts it"
    if a > 0.20:
        return "an attacker who knows the opacity defeats the 90 % mask"
    return "no claim"


def primary_solid(a):
    if a <= 0.05:
        return "the solid mask holds against a fine-tuned attacker"
    if a > 0.10:
        return "the solid mask does not hold against a fine-tuned attacker"
    return "no claim"


def main(root="results"):
    for sc in (1, 0.3):
        R, n = load(f"{root}/2026-12-29-b/opacity_grid_x{sc:g}*_r*.json")
        B, _ = load(f"{root}/2026-12-21-b/scaled_grid_x{sc:g}_r*.json")
        print(f"\n## scale {sc} ({n} people)")
        for k in ("clear_a0_p15", "solid_a0_p15"):
            if k in R and k in B:
                assert abs(R[k]["utility"] - B[k]["utility"]) <= 0.002, ("sanity U", sc, k)
                a1, a0 = (x[k]["recognizers"]["arcface"]["trained"]["acc"] for x in (R, B))
                assert abs(a1 - a0) <= 0.005, ("sanity ArcFace", sc, k, a1, a0)
        for k, r in R.items():
            print(f"{k:20s} U {r['utility']:.3f}  " + "  ".join(
                f"{rec}: plain {x['raw_clear_half']['acc']:.3f} matched {x['raw_matched']['acc']:.3f} trained {x['trained']['acc']:.3f}"
                for rec, x in r["recognizers"].items()))
        if "opacity_90_p8" in R and "opacity_90_p8_inv" in R:
            a, U = best(R["opacity_90_p8_inv"]), R["opacity_90_p8"]["utility"]
            print(f"PRIMARY 1 ({sc}): U {U:.3f}, a {a:.3f} -> {primary_opacity(a, U)}")
        for f in sorted(glob.glob(f"{root}/2026-12-29-b/finetuned_solid_x{sc:g}*_r0.json")):
            x = json.load(open(f))
            v = {k: y["acc"] for k, y in x["finetuned"].items()}
            print(f"PRIMARY 2 ({sc}): solid {v} (linear head {x['frozen_arcface']['trained']['acc']:.4f}, complete {x['complete']}) -> "
                  + primary_solid(v["ft_both"]))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
