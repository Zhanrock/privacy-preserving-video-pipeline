"""
analyze_18b.py -- pre-registered analysis of run 2026-12-18-b (see experiments/LOG.md), written before the run
=============================================================================================================
    python scripts/analyze_18b.py results
Reads committed results only. Blocks:
  1. scaled_base10 (review M3): best of 10 of sweep, bisect and tpe_seeded (2026-12-18-a) rescored on all LFW people, against
     opro_dedup's best of 10 on the same starts as rescored in 2026-12-17-c (scaled_short). Scoring is per setting and
     deterministic, so the two runs are comparable; checked through the clear-face row, which both runs score.
     PRIMARY: opro_dedup > each of sweep, bisect, tpe_seeded; ArcFace, clear gallery; one-sided Mann-Whitney at 5 %, per size.
     Rule: a baseline not beaten at a size -> the searcher is no longer a main contribution at that size.
     Reported whatever they show: trained attacker, FaceNet, SFace; paired wins over the 25 shared starts.
  2. chokepoint_check (review M1): detection rate of the tuned settings per crop format.
     PRIMARY, per size: lfw_tight mean over tuned settings < 0.20 (with lfw_full > 0.50) -> the collapse is attributed to the
     tight-crop format; >= 0.50 -> a property of the video faces; otherwise inconclusive.
     Sanity: cp_replicate within 0.02 of the 2026-12-17-c ChokePoint detection rate of every shared setting.
"""

import glob
import json
import sys

import numpy as np
from scipy.stats import mannwhitneyu

D = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
SC = (("96 px", "1"), ("29 px", "0.3"))
BASE = ("sweep", "bisect", "tpe_seeded")
RECS = ("arcface", "facenet", "sface")
ATT = ("raw_clear", "trained")


def load(f):
    return json.load(open(f))


def privacy(acc, clear, recall, chance):
    e = (1 - recall) * clear + recall * acc
    return float(np.clip(1 - (e - chance) / (clear - chance), 0, 1))


def table(pattern):
    files = [load(f) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    S = {r["key"]: r for x in files for r in x["results"]}
    assert len(S) >= files[0]["n_settings_total"], (pattern, len(S))
    return files[0], S


def start_of(s):
    return load(f"{D}/{s['run']}/{s['file']}").get("start_seed")


print("## 1. scaled_base10: opro_dedup against no-search and seeded baselines, best of 10, all LFW people")
for lab, sc in SC:
    h17, S17 = table(f"{D}/2026-12-17-c/scaled_short_x{sc}_r*.json")
    h18, S18 = table(f"{D}/2026-12-18-b/scaled_base10_x{sc}_r*.json")
    assert h17["n_people"] == h18["n_people"], (h17["n_people"], h18["n_people"])
    c17, c18 = S17["clear_a0_p15"]["recognizers"], S18["clear_a0_p15"]["recognizers"]
    same = all(abs(c17[r][a]["acc"] - c18[r][a]["acc"]) < 1e-9 for r in c18 for a in ATT if r in c17)
    print(f"\n### {lab}: {h18['n_people']} people; clear row identical in 17-c and 18-b: {same}")
    n = h18["n_people"]
    opro = [(r, s) for r in S17.values() for s in r["searches"] if s["method"] == "opro_dedup" and s.get("evals") == 10]
    base = {m: [(r, s) for r in S18.values() for s in r["searches"] if s["method"] == m] for m in BASE}
    for rec in RECS:
        if rec not in c18 or rec not in c17:
            print(f"{rec}: missing")
            continue
        for att in ATT:
            ch = (2 if att == "trained" else 1) / n
            pu = lambda S_clear, r, s: r["utility"] * privacy(r["recognizers"][rec][att]["acc"], S_clear[rec][att]["acc"], s["recall"], ch)
            o = np.array([pu(c17, r, s) for r, s in opro])
            parts = [f"opro_dedup {o.mean():.3f} (median {np.median(o):.3f}, n {len(o)}, worst {o.min():.3f})"]
            for m in BASE:
                b = np.array([pu(c18, r, s) for r, s in base[m]])
                p = mannwhitneyu(o, b, alternative="greater").pvalue
                parts.append(f"{m} {b.mean():.3f} (n {len(b)}) p {p:.4f}")
            tag = " PRIMARY" if rec == "arcface" and att == "raw_clear" else ""
            print(f"{rec:8s} {att:10s} " + " | ".join(parts) + tag)
    # paired over shared starts, ArcFace clear gallery
    def by_start(rows, S_clear):
        return {start_of(s): r["utility"] * privacy(r["recognizers"]["arcface"]["raw_clear"]["acc"],
                                                     S_clear["arcface"]["raw_clear"]["acc"], s["recall"], 1 / n) for r, s in rows}
    o = by_start(opro, c17)
    for m in BASE:
        b = by_start(base[m], c18)
        k = sorted(set(o) & set(b))
        print(f"paired {m}: proposer ahead in {sum(o[i] > b[i] for i in k)} of {len(k)} shared starts")

print("\n## 2. chokepoint_check: detection rate of tuned settings by crop format")
for lab, sc in SC:
    files = [load(f) for f in sorted(glob.glob(f"{D}/2026-12-18-b/chokepoint_check_x{sc}_r*.json"))]
    assert files and all(x["complete"] for x in files)
    R = {r["key"]: r for x in files for r in x["results"]}
    h = files[0]
    tuned = [r for r in R.values() if r["searches"]]
    audit = [r for r in R.values() if not r["searches"] and r["key"] != "clear_a0_p15"]
    m = {k: np.mean([r["detected"][k] for r in tuned]) for k in h["n"]}
    a = {k: np.mean([r["detected"][k] for r in audit]) for k in h["n"]}
    print(f"\n### {lab}: faces {h['median_face_px']:.0f} px, n {h['n']}, sharpness median {h['sharpness_median']}")
    print("tuned (" + str(len(tuned)) + "): " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    print("audit (" + str(len(audit)) + "): " + ", ".join(f"{k} {v:.3f}" for k, v in a.items()))
    lt, lf = m["lfw_tight"], m["lfw_full"]
    verdict = ("collapse attributed to the tight-crop format" if lt < 0.20 and lf > 0.50 else
               "collapse is a property of the video faces" if lt >= 0.50 else "inconclusive")
    print(f"PRIMARY lfw_tight {lt:.3f}, lfw_full {lf:.3f} -> {verdict}")
    try:
        cp = {r["key"]: r for f in glob.glob(f"{D}/2026-12-17-c/chokepoint_x{sc}_r*.json") for r in load(f)["results"]}
        d = [abs(R[k]["detected"]["cp_replicate"] - cp[k]["utility"]) for k in R if k in cp]
        print(f"sanity: cp_replicate vs 17-c over {len(d)} settings, max difference {max(d):.3f} (rule 0.02)")
    except Exception as e:  # noqa: BLE001
        print("sanity not computed:", e)
