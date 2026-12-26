"""
analyze_26a.py -- pre-registered analysis for 2026-12-26-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_26a.py results
Two published anonymizers whose settings come from their sources, not from our searches (extra_anonymizers.py), on all
1,680 LFW people at both sizes, scored like 21-b / 23-a: a = trained (LDA head) accuracy, mean over folds and people,
detector misses not excluded; U = re-detection by YuNet at IoU >= 0.5; union = identified if the ArcFace, FaceNet or
SFace trained attacker succeeds.
PRIMARY 1 (mock review 2 S2; per size; DP-Pix at Fan's defaults, dppix_a16_m16_e0.5_p8; union attacker):
  a <= 0.10 and U >= 0.50 -> "DP-Pix at its published defaults is useful under the cap at this size";
  U < 0.20 -> "DP-Pix at its published defaults removes detectability at this size"; otherwise no qualitative claim.
PRIMARY 2 (mock review 2 S4; per size; deface's default filter, deface_blur_s1.3_ellipse; ArcFace trained attacker):
  a > 0.20 -> "the deface tool's default blur leaves more than a fifth of faces identifiable at this size";
  a <= 0.10 -> "the deface tool's default blur stays under the cap at this size"; otherwise no qualitative claim.
Reported whatever they show: every setting, size and attacker; the DP-Pix eps and m variants; pixelate_a16_p8 (the same
cells without noise) against DP-Pix (what the noise adds); the 7-block DP-Pix rows against 21-b's pixelate_r7_p8; deface
boxes and mosaic.
Sanity (asserted): clear and solid equal 21-b (U within 0.002, ArcFace trained within 0.005) where 21-b has the key.
"""
import glob
import json
import sys

import numpy as np

FAN = "dppix_a16_m16_e0.5_p8"
DEFACE = "deface_blur_s1.3_ellipse"
RECS = ("arcface", "facenet", "sface")


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def per_person(r, n, rec, head="trained"):
    """(people,) mean over the two gallery directions, as 23-a."""
    h = r["recognizers"][rec][head]["hits"]
    return (unpack(h[0], n).astype(float) + unpack(h[1], n)) / 2


def union(r, n, recs=RECS):
    h = [np.array([unpack(s, n) for s in r["recognizers"][k]["trained"]["hits"]]) for k in recs if k in r["recognizers"]]
    return float(np.logical_or.reduce(h).mean())


def load(pattern):
    """{key: row}, n_people; a key appearing in several parts (clear) keeps the first."""
    out, n = {}, None
    for f in sorted(glob.glob(pattern)):
        x = json.load(open(f))
        if not x.get("results"):
            continue
        n = x["n_people"]
        for r in x["results"]:
            out.setdefault(r["key"], r)
    return out, n


def primary_dppix(a, U):
    if a <= 0.10 and U >= 0.50:
        return "DP-Pix at its published defaults is useful under the cap at this size"
    if U < 0.20:
        return "DP-Pix at its published defaults removes detectability at this size"
    return "no qualitative claim"


def primary_deface(a):
    if a > 0.20:
        return "the deface tool's default blur leaves more than a fifth of faces identifiable at this size"
    if a <= 0.10:
        return "the deface tool's default blur stays under the cap at this size"
    return "no qualitative claim"


def main(root="results"):
    for sc in (1, 0.3):
        R, n = load(f"{root}/2026-12-26-a/extra_grid_x{sc:g}_r*.json")
        if not R:
            print(f"scale {sc}: no results")
            continue
        B, nb = load(f"{root}/2026-12-21-b/scaled_grid_x{sc:g}_r*.json")
        for k in ("clear_a0_p15", "solid_a0_p15"):
            if k in R and k in B:
                assert abs(R[k]["utility"] - B[k]["utility"]) <= 0.002, ("sanity U", sc, k)
                a1, a0 = R[k]["recognizers"]["arcface"]["trained"]["acc"], B[k]["recognizers"]["arcface"]["trained"]["acc"]
                assert abs(a1 - a0) <= 0.005, ("sanity ArcFace", sc, k, a1, a0)
        print(f"\n## scale {sc} ({n} people)")
        for k, r in R.items():
            acc = {rec: r["recognizers"][rec]["trained"]["acc"] for rec in RECS if rec in r["recognizers"]}
            print(f"{k:28s} U {r['utility']:.3f}  " + " ".join(f"{a}={v:.3f}" for a, v in acc.items())
                  + f"  union={union(r, n):.3f}")
        if "pixelate_r7_p8" in B:
            b = B["pixelate_r7_p8"]
            print(f"{'21-b pixelate_r7_p8':28s} U {b['utility']:.3f}  arcface={b['recognizers']['arcface']['trained']['acc']:.3f}")
        if FAN in R:
            print(f"PRIMARY 1 ({sc}): {FAN} union {union(R[FAN], n):.3f}, U {R[FAN]['utility']:.3f} -> "
                  + primary_dppix(union(R[FAN], n), R[FAN]["utility"]))
        if DEFACE in R:
            a = R[DEFACE]["recognizers"]["arcface"]["trained"]["acc"]
            print(f"PRIMARY 2 ({sc}): {DEFACE} ArcFace {a:.3f} (U {R[DEFACE]['utility']:.3f}) -> " + primary_deface(a))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
