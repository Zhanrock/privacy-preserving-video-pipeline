"""
analyze_29f.py -- pre-registered analysis for 2026-12-29-f (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_29f.py results
best = the better of the plain attacker and the linear head (analyze_29d.best). U is measured on the released, compressed frame.
PRIMARY 1 (per size; every frame at JPEG quality 75; gaussian_r70_p15, pixelate_r7_p8, pixelate_r6_p8): mean of best restored
  minus best unrestored >= +0.05 -> "restoring still strengthens the attacker after compression"; <= +0.01 -> "compression removes
  the gain"; otherwise no claim.
PRIMARY 2 (29 px, quality 75 and 50, the same settings): any with U >= 0.50 and best restored <= 0.10 -> "compression makes a setting
  useful under the cap"; all with U >= 0.50 above 0.12 -> "compression does not make any of the three useful"; else no claim.
PRIMARY 3 (gaussian_r70_p15 and pixelate_r7_p8, both sizes, network trained only on the people the linear head sees): mean of best
  restored minus head_more >= +0.05 -> "the gain comes from restoring, not from more people"; <= +0.01 -> "from more people"; else no
  claim. head_more is the linear head on unrestored crops with the 4,069 one-photo people added.
PRIMARY 4 (per size, deface default): best restored > 0.10 -> "the deface default is over the cap against the restoring
  attacker"; otherwise "it stays under the cap".
PRIMARY 5 (per size, video frames, gaussian_r50_p8, gaussian_r70_p15, pixelate_r7_p8): mean of best restored minus best unrestored, as
  PRIMARY 1 -> "restoring strengthens the attacker on this video too" / "adds little on this video" / no claim.
Reported whatever they show: quality 50, seeds 1 and 2, pixelate_r4_p0, gaussian_r100_p8, DP-Pix, fallback shares, tracks.
"""
import glob
import json
import sys

import numpy as np

from analyze_29d import best


def lift(d, up, none):
    return up if d >= 0.05 else none if d <= 0.01 else "no claim"


def rescued(rows):
    """rows: (U, a) of the compressed settings."""
    if any(U >= 0.50 and a <= 0.10 for U, a in rows):
        return "compression makes a setting useful under the cap"
    if all(a > 0.12 for U, a in rows if U >= 0.50):
        return "compression does not make any of the three useful"
    return "no claim"


def main(root="results"):
    D, eq = f"{root}/2026-12-29-f", []
    J = ("gaussian_r70_p15", "pixelate_r7_p8", "pixelate_r6_p8")
    for sc in ("1", "0.3"):
        S = {}
        for f in sorted(glob.glob(f"{D}/restorer_opts_x{sc}*_r*.json")):
            x = json.load(open(f))
            if x.get("job"):
                S[x["job"]] = x
        print(f"\n## scale {sc}")
        for k, x in sorted(S.items()):
            print(f"{k:26s} U {x['utility']:.3f} before {best(x['unrestored']):.4f} head+4069 {x['head_more']['acc']:.4f} after {best(x['restored']):.4f} "
                  f"(plain {x['restored']['raw_clear_half']['acc']:.4f} head {x['restored']['trained']['acc']:.4f}) fallback {x['fallback']:.3f} "
                  f"complete {x['complete']}")
        q = [S.get(f"{k}@j75") for k in J]
        if all(q):
            d = np.mean([best(x["restored"]) - best(x["unrestored"]) for x in q])
            print(f"PRIMARY 1 ({sc}): {d:+.3f} ->", lift(d, "restoring still strengthens the attacker after compression", "compression removes the gain"))
        rows = [S.get(f"{k}@j{j}") for k in J for j in (75, 50)]
        if sc == "0.3" and all(rows):
            print("PRIMARY 2 ->", rescued([(x["utility"], best(x["restored"])) for x in rows]))
        eq += [best(x["restored"]) - x["head_more"]["acc"] for k in J[:2] for x in [S.get(f"{k}@fold")] if x]
        if "deface" in S:
            a = best(S["deface"]["restored"])
            print(f"PRIMARY 4 ({sc}): {a:.4f} ->", "over the cap against the restoring attacker" if a > 0.10 else "stays under the cap")
        V = []
        for f in sorted(glob.glob(f"{D}/chokepoint_restore_x{sc}*_r*.json")):
            for r in json.load(open(f)).get("results", []):
                if "restored" in r:
                    b, a = (best(s["frame"]) for s in (r["recognizers"]["arcface"], r["restored"]))
                    V.append((r["key"], b, a))
                    print(f"video {r['key']:18s} U {r['utility']:.3f} before {b:.3f} after {a:.3f} tracks {best(r['recognizers']['arcface']['track']):.3f} -> "
                          f"{best(r['restored']['track']):.3f}")
        V = [v for v in V if not v[0].startswith("solid")]
        if len(V) == 3:
            d = np.mean([a - b for _, b, a in V])
            print(f"PRIMARY 5 ({sc}): {d:+.3f} ->", lift(d, "restoring strengthens the attacker on this video too", "adds little on this video"))
    if len(eq) == 4:
        print(f"\nPRIMARY 3: {np.mean(eq):+.3f} {np.round(eq, 3)} ->", lift(np.mean(eq), "the gain comes from restoring, not from more people", "the gain comes from more people"))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
