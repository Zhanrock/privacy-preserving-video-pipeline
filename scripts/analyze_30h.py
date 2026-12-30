"""
analyze_30h.py -- pre-registered analysis for 2026-12-30-h (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30h.py results
strongest = the maximum of plain and linear head, before and after restoration, over this run (crop aligned on the box) and 30-a (box crop), and the
fine-tuned ArcFace where it was run (29 px, H.264 at rate factor 33, 70 % blur and 6 blocks).
PRIMARY 1 (29 px, rate factor 33; 70 % blur and 6 blocks, each): U >= 0.50 (YuNet) and strongest <= 0.10 -> "useful under the cap after strong H.264"; U < 0.50 or
  strongest > 0.12 -> "not useful"; else no claim.
PRIMARY 2 (per size, 85 % blur, padding 15, the setting nearest the bar of 30-f): strongest > 0.12 -> "over the cap"; <= 0.10 -> "useful under the cap" if U >= 0.50; else no claim.
PRIMARY 3 (29 px, full video frames, gallery of the 25 people alone; gaussian_r110_p8, gaussian_r120_p8, pixelate_r5_p8): best of plain and head, before and after
  restoration > 0.12 in all three -> "among the 25 people alone the survivors are over the cap"; <= 0.10 in all -> "they hold there too"; else no claim.
Reported whatever they show, HERE AND IN THE PAPER: rate factor 23, 96 px, the other detectors after H.264, clear faces at rate factor 33, the average head among the 25.
"""
import glob
import json
import sys

from analyze_29d import best
from analyze_30a import useful


def main(root="results"):
    for sc in ("1", "0.3"):
        J = [json.load(open(f)) for f in glob.glob(f"{root}/2026-12-30-h/r30h_x{sc}_r*.json")]
        S = {x["job"]: x for x in J if x.get("method") == "restorer" and "job" in x}
        A = {x["job"]: x for f in glob.glob(f"{root}/2026-12-30-a/r30a_x{sc}_r*.json") for x in [json.load(open(f))] if x.get("method") == "restorer"}
        T = {f"{x['setting']}@h{x['h264']}": x["finetuned"]["ft_both"]["acc"] for x in J if x.get("method") == "finetuned_arcface" and "finetuned" in x}
        print(f"\n## scale {sc}: {len(J)} files, fine-tuned {T}")
        st = {}
        for k, x in sorted(S.items()):
            o = A.get(k.replace("@box", ""))
            v = [best(x["unrestored"]), best(x["restored"])] + ([best(o["unrestored"]), best(o["restored"])] if o else []) + ([T[k.replace("@box", "")]] if k.replace("@box", "") in T else [])
            st[k] = max(v)
            print(f"  {k:28s} U {x['utility']:.3f} others { {d: round(u, 3) for d, u in x['other_detectors'].items()} } before {v[0]:.4f} after {v[1]:.4f} strongest {st[k]:.4f} complete {x['complete']}")
        if sc == "0.3":
            for k in ("gaussian_r70_p15@h33@box", "pixelate_r6_p8@h33@box"):
                if k in S and k.replace("@box", "") in T:
                    print(f"PRIMARY 1 {k}: ->", useful(S[k]["utility"], st[k]).replace("under the cap", "under the cap after strong H.264"))
        k = "gaussian_r85_p15@box"
        if k in S:
            print(f"PRIMARY 2 ({sc}): U {S[k]['utility']:.3f} {st[k]:.4f} ->", "over the cap" if st[k] > 0.12 else "useful under the cap" if st[k] <= 0.10 and S[k]["utility"] >= 0.5 else "no claim")
        P = {}
        for x in J:
            if x.get("method") == "fullframe":
                for r in x["results"]:
                    P[r["key"]] = max(v[q] for v in r["portal"].values() for q in ("stills_only", "stills_only_plain"))
                    print(f"  video {r['key']:18s} U {r['utility']:.3f} portal", {m: {q: round(z, 3) for q, z in v.items()} for m, v in r["portal"].items()}, "full gallery",
                          {m: round(max(y["acc"] for y in v["frame"].values()), 3) for m, v in r["attack"].items()})
        s = [P.get(k) for k in ("gaussian_r110_p8", "gaussian_r120_p8", "pixelate_r5_p8")]
        if sc == "0.3" and all(s):
            print("PRIMARY 3:", [round(v, 3) for v in s], "->", "among the 25 people alone the survivors are over the cap" if min(s) > 0.12 else "they hold there too" if max(s) <= 0.10 else "no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
