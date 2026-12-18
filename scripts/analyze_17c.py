"""
analyze_17c.py -- pre-registered analysis of run 2026-12-17-c (see experiments/LOG.md)
=====================================================================================
    python scripts/analyze_17c.py results
Reads committed results only. Blocks:
  1. scaled_short: best of the first 10 (and 20) evaluations of opro_dedup, tpe, random_matched on all 1,680 LFW people.
     Primary: opro_dedup > tpe and > random_matched at 10 evaluations, ArcFace, clear gallery, one-sided Mann-Whitney, 5 %, per size.
  2. scaled_facenet: FaceNet half of 2026-12-17-b (best-of-20 of 2026-12-16-a).
  3. chokepoint: rank correlation over settings of trained-attacker re-ID (ArcFace, frames) between LFW (17-b) and ChokePoint.
     Carry-over holds if Spearman >= 0.8, per size. Secondary: tuned settings, track linking, detection rate.
"""

import glob
import json
import sys

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

D = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
SC = (("96 px", "1"), ("29 px", "0.3"))
ATT = ("raw_clear", "trained")
rng = np.random.default_rng(0)


def load(f):
    return json.load(open(f))


def mw(a, b, alt="greater"):
    return mannwhitneyu(a, b, alternative=alt).pvalue


def privacy(acc, clear, recall, chance):
    e = (1 - recall) * clear + recall * acc
    return float(np.clip(1 - (e - chance) / (clear - chance), 0, 1))


def settings(name, sc):
    files = [load(f) for f in sorted(glob.glob(f"{name}_x{sc}_r*.json"))]
    assert len(files) == 10 and all(x["complete"] for x in files), name
    S = {r["key"]: r for x in files for r in x["results"]}
    assert len(S) == files[0]["n_settings_total"], (name, len(S))
    return files[0], S


def searcher_block(name, methods, primary, budgets):
    for lab, sc in SC:
        head, S = settings(f"{D}/2026-12-17-c/{name}", sc)
        n = head["n_people"]
        clear = S["clear_a0_p15"]["recognizers"]
        runs = [(r, s) for r in S.values() for s in r["searches"]]
        print(f"\n### {lab}: {n} people, {len(S)} settings, {len(runs)} searches")
        for ev in budgets:
            for rec in clear:
                for att in ATT:
                    ch = (2 if att == "trained" else 1) / n
                    pu = lambda r, s: r["utility"] * privacy(r["recognizers"][rec][att]["acc"], clear[rec][att]["acc"], s["recall"], ch)
                    v = {m: np.array([pu(r, s) for r, s in runs if s["method"] == m and s.get("evals", 20) == ev]) for m in methods}
                    if not all(len(x) for x in v.values()):
                        continue
                    o = v[primary]
                    tag = " PRIMARY" if (ev == 10 and rec == "arcface" and att == "raw_clear" and name.endswith("scaled_short")) else ""
                    print(f"@{ev:2d} {rec:8s} {att:10s} " + " | ".join(
                        f"{m} {x.mean():.3f} (n {len(x)}, worst {x.min():.3f})" + ("" if m == primary else f" p {mw(o, x):.4f}")
                        for m, x in v.items()) + tag)


print("## 1. scaled_short: 10 and 20 evaluations on all LFW people")
searcher_block("scaled_short", ("opro_dedup", "tpe", "random_matched"), "opro_dedup", (10, 20))

print("\n## 2. scaled_facenet: best-of-20 of 2026-12-16-a, FaceNet")
searcher_block("scaled_facenet", ("opro_explore", "tpe", "tpe_nohaar", "lhs", "random_matched"), "opro_explore", (20,))

print("\n## 3. ChokePoint (25 people, surveillance video, 1,680 LFW distractors)")
for lab, sc in SC:
    cp_head, CP = settings(f"{D}/2026-12-17-c/chokepoint", sc)
    _, LFW = settings(f"{D}/2026-12-17-b/scaled", sc)
    keys = sorted(k for k in CP if k in LFW and k != "clear_a0_p15")
    a = [LFW[k]["recognizers"]["arcface"]["trained"]["acc"] for k in keys]
    b = [CP[k]["recognizers"]["arcface"]["frame"]["trained"]["acc"] for k in keys]
    rho = spearmanr(a, b)[0]
    print(f"\n### {lab}: {cp_head['n_probes']} probes, {cp_head['n_lost']} lost, face {cp_head['median_face_px']} px, {len(keys)} shared settings")
    print(f"PRIMARY rank correlation of trained re-ID, LFW vs ChokePoint: {rho:.3f} -> carry-over {'holds' if rho >= .8 else 'FAILS'} (rule >= 0.8)")
    ua = [LFW[k]["utility"] for k in keys]
    ub = [CP[k]["utility"] for k in keys]
    print(f"detection rate: LFW mean {np.mean(ua):.3f}, ChokePoint mean {np.mean(ub):.3f}, rank correlation {spearmanr(ua, ub)[0]:.3f}")
    tuned = [k for k in keys if CP[k]["searches"]]
    if tuned:
        for rec in CP["clear_a0_p15"]["recognizers"]:
            fr = np.mean([CP[k]["recognizers"][rec]["frame"]["trained"]["acc"] for k in tuned])
            tr = np.mean([CP[k]["recognizers"][rec]["track"]["trained"]["acc"] for k in tuned])
            fc = np.mean([CP[k]["recognizers"][rec]["frame"]["raw_clear"]["acc"] for k in tuned])
            print(f"tuned ({len(tuned)} settings) {rec:8s}: frame clear {100 * fc:.1f} trained {100 * fr:.1f}, track trained {100 * tr:.1f}")
        print(f"tuned settings detection rate: ChokePoint {np.mean([CP[k]['utility'] for k in tuned]):.3f}, "
              f"LFW {np.mean([LFW[k]['utility'] for k in tuned]):.3f}")
    print("audit rows (detected %, ArcFace frame trained %, LFW detected %):")
    for k in keys:
        if not CP[k]["searches"]:
            print(f"  {k:22s} {100 * CP[k]['utility']:5.1f} {100 * CP[k]['recognizers']['arcface']['frame']['trained']['acc']:5.1f} "
                  f"{100 * LFW[k]['utility']:5.1f}")
