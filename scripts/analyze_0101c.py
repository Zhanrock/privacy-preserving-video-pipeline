"""
analyze_0101c.py -- pre-registered analysis for 2027-01-01-c (see experiments/LOG.md), written before the run
============================================================================================================
    python scripts/analyze_0101c.py results
Attackers that learn from covered footage of other people (scripts/person_trained.py), gallery covered the same way, same day, both portals, both sizes.
PRIMARY 1 (black box over the person): the best of all attackers, frozen, linear and tuned, worst of the four cells. < 0.20 -> "the box hides the person from a trained
  attacker too"; >= 0.50 -> "it does not"; else no claim.
PRIMARY 2 (silhouette): best trained minus best frozen, mean of the four cells. >= +0.05 -> "training makes the silhouette worse"; <= 0 -> "no gain from training"; else no claim.
Reported whatever they show, HERE AND IN THE PAPER: every attacker, the clear gallery, galleries of other cameras only, intervals over people, the average head.
"""
import glob
import json
import sys

import numpy as np

FROZEN = ("osnet_ain", "osnet", "resnet50")


def up(h, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:n].astype(bool)


def ci(y, per, B=4000):
    h, ok = up(y["hits"], len(per)), up(y["usable"], len(per))
    rng, u = np.random.default_rng(0), np.unique(per[ok])
    a, b = np.array([h[ok & (per == p)].sum() for p in u]), np.array([(ok & (per == p)).sum() for p in u])
    i = rng.integers(0, len(u), (B, len(u)))
    return [round(float(q), 3) for q in np.percentile(a[i].sum(1) / b[i].sum(1), [2.5, 97.5])]


def main(root="results"):
    cell = {}
    for f in sorted(glob.glob(f"{root}/2027-01-01-[cd]/r0101[cd]_x*_r*.json")):
        x = json.load(open(f))
        per = np.array(x["video_info"]["person"])
        for r in x["video"]:
            A = r["attack"]
            for g in ("matched", "matched_far", "clear", "clear_far"):
                print(x["video_info"]["portal"], x["reid_scale"], r["key"], g, {m: round(v[g]["acc"], 3) for m, v in A.items()})
            fr = max(A[m]["matched"]["acc"] for m in FROZEN)
            t = max((m for m in A if m not in FROZEN), key=lambda m: A[m]["matched"]["acc"])
            cell.setdefault(r["key"], []).append((fr, A[t]["matched"]["acc"]))
            print("   best trained", t, ci(A[t]["matched"], per))
    for k, v in cell.items():
        print(k, [(round(a, 3), round(b, 3)) for a, b in v])
    if "personbox" in cell:
        w = max(max(c) for c in cell["personbox"])
        print(f"PRIMARY 1: worst {w:.3f} of {len(cell['personbox'])} cells ->", "the box hides the person from a trained attacker too" if w < 0.2 else "it does not" if w >= 0.5 else "no claim")
    if "personmask" in cell:
        d = float(np.mean([b - a for a, b in cell["personmask"]]))
        print(f"PRIMARY 2: {d:+.3f} ->", "training makes the silhouette worse" if d >= 0.05 else "no gain from training" if d <= 0 else "no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
