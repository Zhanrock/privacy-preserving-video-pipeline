"""
analyze_0101b.py -- pre-registered analysis for 2027-01-01-b (see experiments/LOG.md), written before the run
============================================================================================================
    python scripts/analyze_0101b.py results
PRIMARY 1 (70 % blur, per size): ArcFace fine-tuned on restored crops (best of its galleries) against the strongest single attack so far (0.525 at 96 px, 0.475 at 29 px).
  >= +0.05 -> "the combination is the stronger attack"; <= 0 -> "no gain from combining"; else no claim.
PRIMARY 2 (average head, margin 25 %, per size): the same attack <= 0.10 -> "stays under the cap"; > 0.12 -> "over the cap"; else no claim.
PRIMARY 3 (per cover: silhouette, box, DeepPrivacy2's body; clear gallery of the same day): the BEST of the three networks, the worse of the two portals, both sizes.
  < 0.20 -> "hides the person from clear footage"; >= 0.50 -> "does not"; else no claim.
PRIMARY 4 (per cover, gallery covered the same way): the same bars -> "hides the person from footage covered the same way" / "does not".
Reported whatever they show, HERE AND IN THE PAPER: the two 4-block settings and the 120 % blur under the combined attack, each network's rate, the other portal a month apart
(both galleries), what YuNet and YOLOX still find, how often the person detector missed the person. If the authors' weights for the body cannot be fetched, that arm is "not run".
"""
import glob
import json
import sys

import numpy as np

SINGLE = {"1": 0.525, "0.3": 0.475}


def share(h, n):
    return float(np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:n].mean())


def main(root="results"):
    P = {}
    for sc in ("1", "0.3"):
        print(f"\n## scale {sc}")
        for f in sorted(glob.glob(f"{root}/2027-01-01-b/r0101b_x{sc}_r*.json")):
            x = json.load(open(f))
            if x["method"] == "finetuned_arcface":
                a = max(v["acc"] for v in x["finetuned"].values())
                a = max(a, *(v["acc"] for v in x["frozen_arcface"].values()))
                print(" restored + fine-tuned", x["setting"] if isinstance(x["setting"], str) else "", x["spec"]["method"], x["spec"]["strength"], f"U {x['utility']:.3f}",
                      {k: round(v["acc"], 4) for k, v in x["finetuned"].items()}, "frozen on restored", {k: round(v["acc"], 4) for k, v in x["frozen_arcface"].items()}, "complete", x["complete"])
                if x["spec"]["method"] == "gaussian" and x["spec"]["strength"] == 70:
                    d = max(v["acc"] for v in x["finetuned"].values()) - SINGLE[sc]
                    print(f"PRIMARY 1 ({sc}): {d:+.3f} ->", "the combination is the stronger attack" if d >= 0.05 else "no gain from combining" if d <= 0 else "no claim")
                if x["spec"]["method"] == "avghead":
                    print(f"PRIMARY 2 ({sc}): {a:.4f} ->", "stays under the cap" if a <= 0.10 else "over the cap" if a > 0.12 else "no claim")
            elif x["method"] == "person_reid":
                i = x["video_info"]
                for r in x["video"]:
                    n = i["probes"]
                    print(" ", i["portal"], r["key"], {k: round(share(v, n), 3) for k, v in r["found"].items()}, {g: {m: round(r["attack"][m][g]["acc"], 3) for m in r["attack"]} for g in r["attack"]["osnet_ain"]})
                    for g in ("clear", "matched"):
                        P.setdefault((r["key"], g), {})[sc, i["portal"]] = max(r["attack"][m][g]["acc"] for m in r["attack"])
    print()
    for (k, g), v in P.items():
        if k != "clear":
            a = max(v.values())
            print(f"PRIMARY {3 if g == 'clear' else 4} ({k}, {g} gallery): worst {a:.3f} of {len(v)} cells ->", "hides the person" if a < 0.2 else "does not" if a >= 0.5 else "no claim", {c: round(y, 3) for c, y in v.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
