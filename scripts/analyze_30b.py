"""
analyze_30b.py -- pre-registered analysis for 2026-12-30-b (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30b.py results
best = the better of the plain attacker and the linear head, ArcFace unless stated. "Strongest" = the maximum of best before and after
restoration, the fine-tuned ArcFace (ft_both) and, for avghead, best with FaceNet and SFace. Repeat -> job: experiments/run_one.sh, r30b.
PRIMARY 1 (per size, avghead_q25): U >= 0.50 and strongest <= 0.10 -> "useful under the cap"; U < 0.50 or strongest > 0.12 -> "not useful"; else no claim.
PRIMARY 2 (per size, the paper's solid mask, padding 15 px, attacker aligned on the box): strongest <= 0.05 -> "the opaque mask holds against an
  attacker who aligns on the box"; > 0.10 -> "it does not hold"; else no claim.
PRIMARY 3 (per size, deface default, aligned on the box): best before or after restoration > 0.10 -> "over the cap"; otherwise "stays under the cap".
PRIMARY 4 (per size, avghead_q25 on video frames, best before or after restoration): bars of primary 1.
PRIMARY 5 (YOLOX-S person boxes kept): avghead_q25 minus blackbox_q25 >= +0.05 -> "the drawn head gives person boxes back"; <= +0.01 -> "it does not"; else no claim.
PRIMARY 6 (96 px, pixelate 7 and 6 blocks padding 8 and 4 blocks padding 0, where no face is found in about three quarters of the probes): mean of best
  restored aligned on the box minus best restored in 29-d / 29-f >= +0.05 -> "our attacker was too weak where no face is found"; <= +0.01 -> "the
  alignment makes no difference"; else no claim.
Reported whatever they show: all other cells, tracks, q10 and q40, the other detectors.
"""
import glob
import json
import sys

import numpy as np

from analyze_29d import best
from analyze_30a import bars, useful


def main(root="results"):
    D = f"{root}/2026-12-30-b"
    for sc in ("1", "0.3"):
        J = {int(f.rsplit("_r", 1)[1][:-5]): json.load(open(f)) for f in glob.glob(f"{D}/r30b_x{sc}_r*.json")}
        print(f"\n## scale {sc}: {len(J)} files")
        S = {x["job"]: x for x in J.values() if x.get("method") == "restorer"}
        T = {x["setting"] + ("@box" if x.get("on_box") else ""): x for x in J.values() if x.get("method") == "finetuned_arcface"}
        R3 = {r["key"]: r for r in J.get(17, {}).get("results", [])}
        old = {}
        for d in ("d", "e", "f"):
            for f in glob.glob(f"{root}/2026-12-29-{d}/restorer*_x{sc}*_r*.json"):
                x = json.load(open(f))
                if "restored" in x and "@" not in x.get("job", ""):
                    old[x["setting"]] = x
        for k, x in sorted(S.items()):
            o = old.get(x["setting"])
            print(f"{k:24s} U {x['utility']:.3f} before {best(x['unrestored']):.4f} after {best(x['restored']):.4f} fallback {x['fallback']:.3f} complete {x['complete']}"
                  + (f"   [box crop: {best(o['unrestored']):.4f} -> {best(o['restored']):.4f}]" if o else ""))
        for k, x in sorted(T.items()):
            print(f"fine-tuned {k:18s} {x['finetuned']['ft_both']['acc']:.4f} (frozen {best(x['frozen_arcface']):.4f}) complete {x['complete']}")
        for k, r in R3.items():
            print(f"  {k:14s} U {r['utility']:.3f} others { {a: round(v, 3) for a, v in r['other_detectors'].items()} } best { {a: round(best(v), 4) for a, v in r['recognizers'].items()} }")

        def strongest(job, setting):
            v = [best(S[job]["unrestored"]), best(S[job]["restored"])]
            v += [T[t]["finetuned"]["ft_both"]["acc"] for t in (setting + "@box" if "@" in job else setting,) if t in T]
            return max(v + ([best(z) for z in R3[setting]["recognizers"].values()] if setting in R3 else []))

        for q in ("avghead_q10", "avghead_q25", "avghead_q40"):
            if q in S and q in T and q in R3:
                a = strongest(q, q)
                print(f"{'PRIMARY 1' if q.endswith('25') else 'reported'} ({sc}) {q}: U {S[q]['utility']:.3f} strongest {a:.4f} ->", useful(S[q]["utility"], a))
        if "solid@box" in S and "solid_a0_p15@box" in T:
            a = strongest("solid@box", "solid_a0_p15")
            print(f"PRIMARY 2 ({sc}): strongest {a:.4f} ->", "the opaque mask holds against an attacker who aligns on the box" if a <= 0.05 else "it does not hold" if a > 0.10 else "no claim")
        if "blackbox_q25@box" in S and "blackbox_q25@box" in T:
            print(f"reported ({sc}) blackbox_q25: strongest {strongest('blackbox_q25@box', 'blackbox_q25'):.4f}")
        if "deface@box" in S:
            a = strongest("deface@box", "deface")
            print(f"PRIMARY 3 ({sc}): {a:.4f} ->", "over the cap" if a > 0.10 else "stays under the cap")
        for r in (r for i in (18, 19) if i in J for r in J[i]["results"] if r["key"] != "clear_a0_p15"):
            b0, b1 = best(r["recognizers"]["arcface"]["frame"]), best(r["restored"]["frame"])
            print(f"  video {r['key']:18s} U {r['utility']:.3f} fallback {r['fallback']:.3f} frames {b0:.3f} -> {b1:.3f} tracks "
                  f"{best(r['recognizers']['arcface']['track']):.3f} -> {best(r['restored']['track']):.3f}")
            if r["key"] == "avghead_q25":
                print(f"PRIMARY 4 ({sc}): ->", useful(r["utility"], max(b0, b1)))
        if J.get(20, {}).get("results"):
            P = {r["key"]: r["person"]["yolox"] for r in J[20]["results"]}
            for k, v in P.items():
                print(f"  person {k:14s} kept {v['agreement']:.3f} count {v['count_ratio']:.3f}")
            d = P["avghead_q25"]["agreement"] - P["blackbox_q25"]["agreement"]
            print(f"PRIMARY 5: {d:+.3f} ->", bars(d, 0.01, 0.05, "it does not", "the drawn head gives person boxes back"))
        K = ("pixelate_r7_p8", "pixelate_r6_p8", "pixelate_r4_p0")
        if all(f"{k}@box" in S and k in old for k in K):
            d = np.mean([best(S[f"{k}@box"]["restored"]) - best(old[k]["restored"]) for k in K])
            print(f"{'PRIMARY 6' if sc == '1' else 'reported'} ({sc}): {d:+.3f} ->", bars(d, 0.01, 0.05, "the alignment makes no difference", "our attacker was too weak where no face is found"))


if __name__ == "__main__":
    main(*sys.argv[1:])
