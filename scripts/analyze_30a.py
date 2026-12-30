"""
analyze_30a.py -- pre-registered analysis for 2026-12-30-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30a.py results
best = the better of the plain attacker and the linear head (analyze_29d.best), ArcFace unless stated. Repeat -> job: experiments/run_one.sh, r30a.
PRIMARY 1 (per size, average-face mask, padding 8): a = the strongest of: best for ArcFace, FaceNet and SFace; best after restoration;
  the fine-tuned ArcFace (ft_both). U >= 0.50 and a <= 0.10 -> "useful under the cap"; U < 0.50 or a > 0.12 -> "not useful under the cap"; else no claim.
PRIMARY 2 (per size, the same mask on video frames): a = the better of best before and after restoration, ArcFace. Same bars.
PRIMARY 3 (YOLOX-S person boxes kept, padding 8): average face minus solid mask >= +0.05 -> "the drawn face gives person boxes back";
  <= +0.01 -> "it does not"; else no claim.
PRIMARY 4 (per size, the settings with U >= 0.50 among the seven restored here, the ones nearest the cap for the linear head): all above
  0.12 after restoration -> "the settings nearest the cap are over it"; else no claim.
PRIMARY 5 (70 % blur, 7 and 6 blocks, both sizes): mean of best with the Fantomas-style network minus best with our U-Net (29-d):
  >= +0.05 -> "the published design is stronger"; <= -0.05 -> "ours is stronger"; otherwise "within 5 points of each other".
PRIMARY 6 (per size, H.264 at CRF 23, the same three settings): mean of best restored minus best unrestored >= +0.05 -> "restoring still
  strengthens the attacker after H.264"; <= +0.01 -> "H.264 removes the gain"; else no claim.
Reported whatever they show: CRF 33, every other setting, re-detection by RetinaFace and Haar cascades, tracks, fallback shares, paddings 0 and 15.
"""
import glob
import json
import sys

import numpy as np

from analyze_29d import best

THREE = ("gaussian_r70_p15", "pixelate_r7_p8", "pixelate_r6_p8")


def useful(U, a):
    if U >= 0.50 and a <= 0.10:
        return "useful under the cap"
    return "not useful under the cap" if U < 0.50 or a > 0.12 else "no claim"


def bars(d, lo, hi, below, above, mid="no claim"):
    return above if d >= hi else below if d <= lo else mid


def main(root="results"):
    D, fant = f"{root}/2026-12-30-a", []
    for sc in ("1", "0.3"):
        J = {int(f.rsplit("_r", 1)[1][:-5]): json.load(open(f)) for p in ("", ".0") for f in glob.glob(f"{D}/r30a_x{sc}{p}_r*.json")}
        print(f"\n## scale {sc}: {len(J)} files")
        S = {x["job"]: x for x in J.values() if x.get("method") == "restorer"}
        old = {x["setting"]: x for f in glob.glob(f"{root}/2026-12-29-d/restorer_x{sc}*_r*.json") for x in [json.load(open(f))]}
        for k, x in sorted(S.items()):
            print(f"{k:24s} U {x['utility']:.3f} before {best(x['unrestored']):.4f} after {best(x['restored']):.4f} fallback {x['fallback']:.3f} "
                  f"complete {x['complete']} {x['minutes']:.0f} min")
        a, U = [], None
        if 17 in J:
            for r in J[17]["results"]:
                b = {n: best(v) for n, v in r["recognizers"].items()}
                print(f"  {r['key']:20s} U {r['utility']:.3f} others { {k: round(v, 3) for k, v in r['other_detectors'].items()} } best { {k: round(v, 4) for k, v in b.items()} }")
                if r["key"] == "avgface_p8":
                    a, U = a + list(b.values()), r["utility"]
        if 18 in J:
            a.append(J[18]["finetuned"]["ft_both"]["acc"])
            print("  fine-tuned ArcFace", J[18]["setting"] if "setting" in J[18] else "", round(a[-1], 4))
        if "avgface_p8" in S and U is not None and 18 in J:
            a += [best(S["avgface_p8"]["restored"]), best(S["avgface_p8"]["unrestored"])]
            print(f"PRIMARY 1 ({sc}): U {U:.3f} a {max(a):.4f} ->", useful(U, max(a)))
        for r in (r for i in (19, 20, 21) if i in J for r in J[i]["results"] if r["key"] != "clear_a0_p15"):
            b0, b1 = best(r["recognizers"]["arcface"]["frame"]), best(r["restored"]["frame"])
            print(f"  video {r['key']:18s} U {r['utility']:.3f} fallback {r['fallback']:.3f} frames {b0:.3f} -> {b1:.3f} tracks "
                  f"{best(r['recognizers']['arcface']['track']):.3f} -> {best(r['restored']['track']):.3f}")
            if r["key"] == "avgface_p8":
                print(f"PRIMARY 2 ({sc}): ->", useful(r["utility"], max(b0, b1)))
        if J.get(22, {}).get("results"):
            P = {r["key"]: r["person"]["yolox"] for r in J[22]["results"]}
            for k, v in P.items():
                print(f"  person {k:18s} kept {v['agreement']:.3f} count {v['count_ratio']:.3f} bins {v.get('agreement_bins')}")
            d = P["avgface_p8"]["agreement"] - P["solid_a0_p8"]["agreement"]
            print(f"PRIMARY 3: {d:+.3f} ->", bars(d, 0.01, 0.05, "it does not", "the drawn face gives person boxes back"))
        near = [x for k, x in S.items() if "@" not in k and k != "avgface_p8" and x["utility"] >= 0.50]
        if near:
            m = min(best(x["restored"]) for x in near)
            print(f"PRIMARY 4 ({sc}): {len(near)} settings, lowest {m:.4f} ->", "the settings nearest the cap are over it" if m > 0.12 else "no claim")
        fant += [best(S[f"{k}@fant"]["restored"]) - best(old[k]["restored"]) for k in THREE if f"{k}@fant" in S and k in old]
        h = [S.get(f"{k}@h23") for k in THREE]
        if all(h):
            d = np.mean([best(x["restored"]) - best(x["unrestored"]) for x in h])
            print(f"PRIMARY 6 ({sc}): {d:+.3f} ->", bars(d, 0.01, 0.05, "H.264 removes the gain", "restoring still strengthens the attacker after H.264"))
    if len(fant) == 6:
        print(f"\nPRIMARY 5: {np.mean(fant):+.3f} {np.round(fant, 3)} ->", bars(np.mean(fant), -0.05, 0.05, "ours is stronger", "the published design is stronger", "within 5 points of each other"))


if __name__ == "__main__":
    main(*sys.argv[1:])
