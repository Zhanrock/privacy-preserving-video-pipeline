"""
analyze_31c.py -- pre-registered check for 2026-12-31-c (see experiments/LOG.md), written before the run
========================================================================================================
    python scripts/analyze_31c.py results
In 31-a GFPGAN made every attack worse than no restoration. PRIMARY (96 px, clear faces, one way): plain rate after GFPGAN >= 0.80 -> "the restorer is used
correctly, and the blurs of 31-a are outside its range"; < 0.80 -> "the GFPGAN rates say nothing about published restorers" and they are not reported as an attack.
Reported whatever they show, here and in the paper: 29 px, blurs of 20 and 30 % of the face width.
"""
import glob
import json
import sys

from eval_scaled import unpack


def main(root="results"):
    for sc in ("1", "0.3"):
        for f in sorted(glob.glob(f"{root}/2026-12-31-[ce]/r31[ce]_x{sc}_r*.json")):
            x = json.load(open(f))
            if x.get("method") in ("none", "restorer", "context"):
                continue
            before = unpack(x["unrestored"]["raw_clear_half"]["hits"][0], x["n_people"]).mean()
            after = x["one_way"]["raw_clear_half"]["acc"]
            print(sc, x["setting"], f"one way: before {before:.4f} after {after:.4f}", {k: {a: round(y["acc"], 4) for a, y in x[k].items()} for k in ("unrestored", "restored") if k in x})
            if sc == "1" and x["setting"] == "clear":
                print("PRIMARY:", "used correctly, outside its range" if after >= 0.80 else "the GFPGAN rates say nothing")


if __name__ == "__main__":
    main(*sys.argv[1:])
