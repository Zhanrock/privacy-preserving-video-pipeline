"""
analyze_29e.py -- pre-registered analysis for 2026-12-29-e (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_29e.py results
best = the better of the plain attacker and the linear head on restored crops (analyze_29d.best).
CONTROL (per size, solid mask): best <= 0.02, otherwise the restoring attacker's numbers are not used.
PRIMARY (29 px): the candidates are the 21-b grid settings with U >= 0.50 and linear-head a <= 0.10 (none exists at 96 px).
  If best > 0.12 after restoration for every candidate (29-d and this run) -> "no setting of the grid stays useful under the cap
  against the restoring attacker"; if one has best <= 0.10 -> "at least one setting survives"; otherwise no claim.
"""
import glob
import json
import sys

from analyze_29d import best


def verdict(rates):
    if all(r > 0.12 for r in rates):
        return "no setting of the grid stays useful under the cap against the restoring attacker"
    if any(r <= 0.10 for r in rates):
        return "at least one setting survives"
    return "no claim"


def main(root="results"):
    for sc in ("1", "0.3"):
        G = {r["key"]: r for f in glob.glob(f"{root}/2026-12-21-b/scaled_grid_x{sc}_r*.json") for r in json.load(open(f))["results"]}
        cand = [k for k, r in G.items() if r["utility"] >= 0.50 and r["recognizers"]["arcface"]["trained"]["acc"] <= 0.10]
        S = {}
        for f in sorted(glob.glob(f"{root}/2026-12-29-d/restorer_x{sc}*_r*.json") + glob.glob(f"{root}/2026-12-29-e/restorer_more_x{sc}*_r*.json")):
            x = json.load(open(f))
            S[x["setting"]] = x
        print(f"\n## scale {sc}: candidates {sorted(cand)}")
        for k, x in sorted(S.items()):
            print(f"{k:18s} U {x['utility']:.3f} before {best(x['unrestored']):.4f} after {best(x['restored']):.4f} "
                  f"(plain {x['restored']['raw_clear_half']['acc']:.4f}, head {x['restored']['trained']['acc']:.4f}) complete {x['complete']}")
        solid = next((x for k, x in S.items() if k.startswith("solid")), None)
        if solid:
            print(f"CONTROL ({sc}): {best(solid['restored']):.4f} -> {'passes' if best(solid['restored']) <= 0.02 else 'FAILS'}")
        if sc == "0.3" and cand:
            missing = [k for k in cand if k not in S]
            print("PRIMARY ->", f"missing {missing}" if missing else verdict([best(S[k]["restored"]) for k in cand]))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
