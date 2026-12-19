"""
analyze_19a.py -- analysis of run 2026-12-19-a (small-face recall, mock review 1 S1), as registered in experiments/LOG.md
======================================================================================================================
    python scripts/analyze_19a.py results
Reads committed results only.
  1. Recall of YuNet, RetinaFace and Haar on WIDER FACE val faces of 20-39 px (19-a) next to the >= 40 px recall (17-a).
  2. REGISTERED USE: the 29 px privacy-utility score of every search in scaled_short (17-c, opro_dedup best of 10) and
     scaled_base10 (18-b, sweep / bisect / tpe_seeded) recomputed with the 20-39 px recall of the setting's detector and
     threshold in place of the recall measured by the search, then the 18-b primary comparison repeated at 29 px:
     opro_dedup > each baseline, ArcFace, clear gallery, one-sided Mann-Whitney at 5 %. Reported next to the registered
     18-b outcome; it does not replace it. Trained attacker and the >= 40 px full-WIDER recall are shown too.
"""

import glob
import json
import sys

import numpy as np
from scipy.stats import mannwhitneyu

D = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
BASE = ("sweep", "bisect", "tpe_seeded")


def load(f):
    return json.load(open(f))


def privacy(acc, clear, recall, chance):
    e = (1 - recall) * clear + recall * acc
    return float(np.clip(1 - (e - chance) / (clear - chance), 0, 1))


def curves(pattern):
    out, raw = {}, {}
    for f in sorted(glob.glob(pattern)):
        x = load(f)
        if "curve" not in x:  # skipped cell (one detector per repeat)
            continue
        c = {k: v["overall_recall"] for k, v in x["curve"].items()}
        raw[x["detector"]] = (c, x["curve"][next(iter(c))]["total_gt_faces"])
        out[x["detector"]] = (lambda t, c=c: c["any"]) if "any" in c else \
            (lambda t, c=c: float(np.interp(t, [float(k) for k in c], list(c.values()))))
    return out, raw


RS, rs_raw = curves(f"{D}/2026-12-19-a/recall_small_x1_r*.json")
RF, rf_raw = curves(f"{D}/2026-12-17-a/recall_full_x1_r*.json")
assert set(RS) == {"yunet", "retinaface", "haar_cascade"}, RS.keys()

print("## 1. Detector recall, WIDER FACE val: faces 20-39 px (19-a) | faces >= 40 px (17-a)")
for det in RS:
    c, n = rs_raw[det]
    f, nf = rf_raw[det]
    pts = [k for k in ("any", "0.30", "0.50", "0.70", "0.90") if k in c]
    print(f"{det:12s} n {n} | {nf}: " + ", ".join(f"@{k} {c[k]:.3f} | {f[k]:.3f}" for k in pts))


def table(pattern):
    files = [load(f) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    return files[0], {r["key"]: r for x in files for r in x["results"]}


h17, S17 = table(f"{D}/2026-12-17-c/scaled_short_x0.3_r*.json")
h18, S18 = table(f"{D}/2026-12-18-b/scaled_base10_x0.3_r*.json")
n = h18["n_people"]
c17, c18 = S17["clear_a0_p15"]["recognizers"], S18["clear_a0_p15"]["recognizers"]
rows = {"opro_dedup": [(r, s, c17) for r in S17.values() for s in r["searches"] if s["method"] == "opro_dedup" and s.get("evals") == 10]}
rows.update({m: [(r, s, c18) for r in S18.values() for s in r["searches"] if s["method"] == m] for m in BASE})

print(f"\n## 2. 29 px, {n} LFW people, best of 10: P x U with search recall | >= 40 px full recall | 20-39 px recall")
for att in ("raw_clear", "trained"):
    ch = (2 if att == "trained" else 1) / n
    for rec in ("arcface", "facenet", "sface"):
        if rec not in c17 or rec not in c18:
            continue
        V = {}
        for lab, rfun in (("search", None), ("full>=40", RF), ("small20-39", RS)):
            V[lab] = {m: np.array([r["utility"] * privacy(r["recognizers"][rec][att]["acc"], C[rec][att]["acc"],
                                                          s["recall"] if rfun is None else rfun[s["detector"]](s["conf"]), ch)
                                   for r, s, C in L]) for m, L in rows.items()}
        for lab, v in V.items():
            o = v["opro_dedup"]
            tag = " PRIMARY(S1 use)" if (rec, att, lab) == ("arcface", "raw_clear", "small20-39") else \
                " (registered 18-b)" if (rec, att, lab) == ("arcface", "raw_clear", "search") else ""
            print(f"{rec:8s} {att:10s} {lab:11s} opro_dedup {o.mean():.3f} (n {len(o)}) | " + " | ".join(
                f"{m} {v[m].mean():.3f} p {mannwhitneyu(o, v[m], alternative='greater').pvalue:.4f}" for m in BASE) + tag)

print("\nDetectors used by the best settings (29 px):")
for m, L in rows.items():
    d = {}
    for _, s, _ in L:
        d[s["detector"]] = d.get(s["detector"], 0) + 1
    rec_s = np.mean([RS[s["detector"]](s["conf"]) for _, s, _ in L])
    rec_f = np.mean([s["recall"] for _, s, _ in L])
    print(f"  {m:11s} {d}; mean recall search {rec_f:.3f}, 20-39 px {rec_s:.3f}")
