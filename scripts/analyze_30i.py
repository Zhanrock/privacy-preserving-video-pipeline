"""
analyze_30i.py -- pre-registered analysis for 2026-12-30-i (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30i.py results
PRIMARY 1 (29 px, H.264 at rate factor 33, 70 % blur): strongest of 30-a, 30-h and the ArcFace fine-tuned on aligned crops <= 0.10 -> "still useful under the cap";
  > 0.12 -> "not useful"; else no claim.
PRIMARY 2 (5 blocks: 96 px padding 0 and 8, 29 px padding 8, each): best of plain and head, before and after restoration, aligned crop, <= 0.10 -> "stays under the cap";
  > 0.12 -> "over the cap"; else no claim.
PRIMARY 3 (per size, average head, for YuNet and for RetinaFace each): coverage >= 0.95 x clear and mean count error <= clear + 0.05 -> "face tracking keeps working";
  coverage < 0.90 x clear or count error > clear + 0.15 -> "it does not"; else no claim. Verdict "for both" only if it holds for both detectors.
PRIMARY 4 (per size, person tracker, black mask): the same rule -> "counting people needs no face".
Reported whatever they show, HERE AND IN THE PAPER: the blurs and pixelations, one-track shares, the fine-tuned ArcFace on 6 blocks aligned, fine-tuned or restoring.
"""
import glob
import json
import sys

import numpy as np

from analyze_29d import best


def unpack(h, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:n].astype(bool)


def summary(x, c):
    v = [q[c] for q in x["sequences"].values()]
    return (sum(q["covered"] for q in v) / sum(q["person_frames"] for q in v), float(np.mean([abs(q["tracks"] - q["people"]) / q["people"] for q in v])),
            sum(q["one_track"] for q in v) / sum(q["people"] for q in v), sum(q["tracks"] for q in v), sum(q["people"] for q in v))


def verdict(a, clear, yes, no):
    return yes if a[0] >= 0.95 * clear[0] and a[1] <= clear[1] + 0.05 else no if a[0] < 0.90 * clear[0] or a[1] > clear[1] + 0.15 else "no claim"


def main(root="results"):
    for sc in ("1", "0.3"):
        J = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/2026-12-30-i/r30i_x{sc}_r*.json"))]
        print(f"\n## scale {sc}: {len(J)} files")
        for x in J:
            if x.get("method") == "restorer" and "job" in x:
                a = max(best(x["unrestored"]), best(x["restored"]))
                print(f"PRIMARY 2 {x['job']}: U {x['utility']:.3f} before {best(x['unrestored']):.4f} after {best(x['restored']):.4f} complete {x['complete']} ->",
                      "stays under the cap" if a <= 0.10 else "over the cap" if a > 0.12 else "no claim")
            if x.get("method") == "finetuned_arcface" and "finetuned" in x:
                a = x["finetuned"]["ft_both"]["acc"]
                print(f"  fine-tuned, aligned, {x['setting']} H.264 {x['h264']}: {a:.4f} (linear {x['frozen_arcface']['trained']['acc']:.4f}) complete {x['complete']}")
                if x["setting"] == "gaussian_r70_p15":
                    s = max(a, 0.0929)
                    print("PRIMARY 1:", f"{s:.4f} ->", "still useful under the cap" if s <= 0.10 else "not useful" if s > 0.12 else "no claim")
        X = {x["key"]: x for x in J if x.get("method") == "tracking" and x.get("sequences")}
        for c in ("yunet", "retinaface", "person"):
            S = {k: summary(x, c) for k, x in X.items()}
            for k, v in S.items():
                print(f"  {c:10s} {k:18s} coverage {v[0]:.3f} count error {v[1]:.3f} one track {v[2]:.3f} tracks {v[3]} people {v[4]} sequences {len(X[k]['sequences'])} complete {X[k]['complete']}")
            if "clear" in S:
                if c != "person" and "avghead_q25" in S:
                    print(f"PRIMARY 3 ({sc}, {c}):", verdict(S["avghead_q25"], S["clear"], "face tracking keeps working", "it does not"))
                if c == "person" and "blackbox_q25" in S:
                    print(f"PRIMARY 4 ({sc}):", verdict(S["blackbox_q25"], S["clear"], "counting people needs no face", "it does"))


if __name__ == "__main__":
    main(*sys.argv[1:])
