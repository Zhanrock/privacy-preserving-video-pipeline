"""
analyze_31e.py -- pre-registered analysis for DeepPrivacy2 with a margin, 2026-12-31-e (see experiments/LOG.md), written before the run
=====================================================================================================================================
    python scripts/analyze_31e.py results
PRIMARY (per size): the face box grown by 25 % of the face width before DeepPrivacy2 replaces it. U >= 0.50 (YuNet) and strongest face attack (plain, matched, head,
  before and after our restorer) <= 0.10 -> "useful under the cap with a margin"; U < 0.50 or attack > 0.12 -> "a margin does not make it so"; else no claim.
Reported whatever they show, HERE AND IN THE PAPER: the wide view under it, its rates per detector, the rates without the margin beside them.
"""
import glob
import json
import sys

from analyze_31a import strongest


def main(root="results"):
    for sc in ("1", "0.3"):
        for f in sorted(glob.glob(f"{root}/2026-12-31-[bdefg]/r31[bdefg]_x{sc}_r*.json")):
            x = json.load(open(f))
            if x.get("method") == "restorer" and "job" in x:
                a = max(strongest(x["unrestored"]), strongest(x["restored"]))
                print(sc, x["job"], f"U {x['utility']:.3f}", x["other_detectors"], {k: {a: round(y["acc"], 4) for a, y in x[k].items()} for k in ("unrestored", "restored")}, "complete", x["complete"])
                if "q25" in x["job"]:
                    print(f"PRIMARY ({sc}): strongest {a:.4f} ->", "useful under the cap with a margin" if x["utility"] >= 0.5 and a <= 0.10 else "a margin does not make it so" if x["utility"] < 0.5 or a > 0.12 else "no claim")
            if x.get("method") == "context":
                for r in x["results"]:
                    print(sc, "wide view", r["key"], {m: round(max(y["acc"] for y in v.values()), 3) for m, v in r["attack"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
