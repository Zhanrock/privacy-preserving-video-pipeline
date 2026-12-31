"""
analyze_31f.py -- pre-registered analysis of the flat-box control, 2026-12-31-f (see experiments/LOG.md), written before the run
================================================================================================================================
    python scripts/analyze_31f.py results
In 31-a OSNet-AIN named 93 / 94 % of the video tracks under the average head and 66 / 64 % under a black box of the same extent (clear gallery). Control: the same box in
the mean colour of the average head, so nothing head-like is drawn. PRIMARY (per size, OSNet-AIN, clear gallery):
  flat box >= average head - 0.05 -> "it is the colour or the black, not the drawn head"; flat box <= black + 0.05 -> "it is the drawn head"; else "both or neither: no claim".
Reported whatever they show: the other two networks and the other galleries. The DeepPrivacy2 jobs of this run: analyze_31a.py and analyze_31e.py.
"""
import glob
import json
import sys


def main(root="results"):
    for sc in ("1", "0.3"):
        for f in sorted(glob.glob(f"{root}/2026-12-31-f/r31f_x{sc}_r2.json")):
            x = json.load(open(f))
            v = {r["key"]: r["attack"] for r in x["video"]}
            for k, a in v.items():
                print(sc, k, {m: {g: round(y["acc"], 3) for g, y in z.items()} for m, z in a.items()})
            h, b, c = (v[k]["osnet_ain"]["clear"]["acc"] for k in ("avghead_q25", "blackbox_q25", "flatbox_q25"))
            print(f"PRIMARY ({sc}): head {h:.3f} black {b:.3f} flat {c:.3f} ->",
                  "it is the colour or the black, not the drawn head" if c >= h - 0.05 else "it is the drawn head" if c <= b + 0.05 else "both or neither: no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
