"""
analyze_29d.py -- pre-registered analysis for 2026-12-29-d (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_29d.py results
best = the better of the plain attacker (raw_clear_half) and the linear head (trained), frozen ArcFace.
PRIMARY 1 (per size): mean over the five settings of best(restored) - best(unrestored): >= +0.05 -> "restoring the face
  strengthens the attacker"; <= +0.01 -> "restoration by this network adds little"; otherwise no claim.
PRIMARY 2 (29 px, pixelate_r6_p8): identified if the fine-tuned ArcFace (29-c) or the fine-tuned FaceNet (this run), ft_both,
  succeeds: a <= 0.12 -> "holds against either fine-tuned recognizer"; a > 0.20 -> "defeated"; otherwise no claim.
PRIMARY 3 (per size, ChokePoint frames, 90 % mask as released, best of plain and linear head, ArcFace): a > 0.20 -> "the 90 %
  mask does not hide people on this video either"; U >= 0.50 and a <= 0.12 -> "useful under the cap on video"; else no claim.
Reported whatever they show: every setting, recognizer, opacity and view; restored 6 blocks at 29 px against the 0.12 bar.
"""
import glob
import json
import sys

import numpy as np


def bits(h, n):
    return np.array([np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n] for s in h], bool)


def best(s):
    return max(s["raw_clear_half"]["acc"], s["trained"]["acc"])


def v_restore(d):
    return ("restoring the face strengthens the attacker" if d >= 0.05 else
            "restoration by this network adds little" if d <= 0.01 else "no claim")


def v_union(a):
    return "holds against either fine-tuned recognizer" if a <= 0.12 else "defeated" if a > 0.20 else "no claim"


def v_video(a, U):
    return ("the 90 % mask does not hide people on this video either" if a > 0.20 else
            "useful under the cap on video" if U >= 0.50 and a <= 0.12 else "no claim")


def main(root="results"):
    D = f"{root}/2026-12-29-d"
    for sc in ("1", "0.3"):
        print(f"\n## scale {sc}")
        lifts = []
        for f in sorted(glob.glob(f"{D}/restorer_x{sc}*_r*.json")):
            x = json.load(open(f))
            b, r = best(x["unrestored"]), best(x["restored"])
            lifts.append(r - b)
            print(f"restorer {x['setting']:17s} U {x['utility']:.3f} before {b:.3f} after {r:.3f} "
                  f"(plain {x['restored']['raw_clear_half']['acc']:.3f}, head {x['restored']['trained']['acc']:.3f}) n {x['n_people']} "
                  f"train {x['n_train_photos']} complete {x['complete']}")
        if len(lifts) == 5:
            print(f"PRIMARY 1 ({sc}): mean change {np.mean(lifts):+.3f} -> {v_restore(np.mean(lifts))}")
        for f in sorted(glob.glob(f"{D}/finetuned_facenet_coarse_x{sc}*_r[01].json")):
            x = json.load(open(f))
            for g in glob.glob(f"{root}/2026-12-29-c/finetuned_coarse_x{sc}*_r*.json"):
                y = json.load(open(g))
                if y["setting"] != x["setting"]:
                    continue
                assert x["n_people"] == y["n_people"] and x["folds"] == y["folds"]
                u = (bits(x["finetuned"]["ft_both"]["hits"], x["n_people"]) | bits(y["finetuned"]["ft_both"]["hits"], y["n_people"])).mean()
                print(f"{x['setting']}: FaceNet {x['finetuned']['ft_both']['acc']:.3f} ArcFace {y['finetuned']['ft_both']['acc']:.3f} union {u:.3f}")
                if sc == "0.3" and x["setting"] == "pixelate_r6_p8":
                    print("PRIMARY 2 ->", v_union(u))
        R = {}
        for f in sorted(glob.glob(f"{D}/chokepoint_opacity_x{sc}*_r*.json")):
            x = json.load(open(f))
            for r in x["results"]:
                R.setdefault(r["key"], r)
        for k, r in sorted(R.items()):
            print(f"video {k:20s} U {r['utility']:.3f} " + "  ".join(
                f"{n}: plain {s['frame']['raw_clear_half']['acc']:.3f} head {s['frame']['trained']['acc']:.3f}" for n, s in r["recognizers"].items()))
        if "opacity_90_p8" in R:
            r = R["opacity_90_p8"]
            a = best(r["recognizers"]["arcface"]["frame"])
            print(f"PRIMARY 3 ({sc}): U {r['utility']:.3f} a {a:.3f} -> {v_video(a, r['utility'])}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
