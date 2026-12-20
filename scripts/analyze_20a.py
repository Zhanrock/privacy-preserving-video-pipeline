"""
analyze_20a.py -- pre-registered analysis for 2026-12-20-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_20a.py results [--s3-only]
Reads committed results only.
  1. person_utility_bins (review M4 follow-up): where does the person-detection loss of 19-b come from?
     Reference person boxes (clear image) are binned by the widest anonymized face whose centre lies inside them:
     none, small (< 16 px), mid (16-39 px), large (>= 40 px). Per bin: mean agreement over the tuned settings.
     PRIMARY (YOLOX, tuned settings): agreement in "none" >= 0.95 and in "large" < 0.80 -> the loss is local to people whose
     face is anonymized and grows with face size (paper: the cost falls on near, large-faced people); "none" < 0.90 -> the
     loss is not local (anonymization changes detections of people without an anonymized face, e.g. through crowd context);
     otherwise reported without a qualitative claim. Also reported: agreement at IoU 0.3, HOG, the three defaults.
     Sanity: overall agreement of every setting equals 19-b's value for the same key (same images, same code path).
  2. S3 capped view (review S3), existing files, descriptive only (no test): for each search's best of 10
     (opro_dedup from 2026-12-17-c scaled_short; sweep, bisect, tpe_seeded from 2026-12-18-b scaled_base10), the end-to-end
     re-identification rate e = (1 - recall) * clear + recall * acc of the ArcFace trained attacker (and plain), and U.
     For caps 5, 10, 20 %: share of searches whose best setting meets the cap and the mean U of those.
"""

import glob
import json
import sys

import numpy as np

D = (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "results").rstrip("/")
S3_ONLY = "--s3-only" in sys.argv
BINS = ("none", "small", "mid", "large")


def load(f):
    return json.load(open(f))


def rows(pattern):
    files = [load(f) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    return files, {r["key"]: r for x in files for r in x["results"]}


if not S3_ONLY:
    print("## 1. person_utility_bins")
    files, R = rows(f"{D}/2026-12-20-a/person_utility_bins_x1_r*.json")
    _, R19 = rows(f"{D}/2026-12-19-b/person_utility_x1_r*.json")
    h = files[0]
    print(f"reference boxes by bin: {h['bins_ref']}")
    for k in h["detectors"]:
        d = [abs(R[s]["person"][k]["agreement"] - R19[s]["person"][k]["agreement"]) for s in R if s in R19]
        print(f"sanity {k}: max |20a - 19b| over {len(d)} settings {max(d):.4f}")
    defaults = {"gaussian_r70_p15", "pixelate_r8_p15", "gaussian_r100_p25"}
    groups = {"tuned": [r for r in R.values() if r["searches"]],
              "defaults": [r for k, r in R.items() if k in defaults]}
    for k in h["detectors"]:
        for g, rs in groups.items():
            m = {b: np.mean([r["person"][k]["agreement_bins"][b] for r in rs if r["person"][k]["agreement_bins"][b] is not None])
                 for b in BINS}
            i03 = np.mean([r["person"][k]["agreement_iou03"] for r in rs])
            all_ = np.mean([r["person"][k]["agreement"] for r in rs])
            line = f"{k:5s} {g:8s} n {len(rs)}: all {all_:.3f}, IoU0.3 {i03:.3f}, " + ", ".join(f"{b} {v:.3f}" for b, v in m.items())
            if k == ("yolox" if "yolox" in h["detectors"] else "hog") and g == "tuned":
                v = ("loss local to anonymized faces, grows with face size" if m["none"] >= 0.95 and m["large"] < 0.80 else
                     "loss not local" if m["none"] < 0.90 else "no qualitative claim")
                line += f"  PRIMARY -> {v}"
            print(line)

print("\n## 2. S3 capped view (descriptive): best of 10, all LFW people, ArcFace")
for lab, sc in (("96 px", "1"), ("29 px", "0.3")):
    _, S17 = rows(f"{D}/2026-12-17-c/scaled_short_x{sc}_r*.json")
    _, S18 = rows(f"{D}/2026-12-18-b/scaled_base10_x{sc}_r*.json")
    meth = {"opro_dedup": [(r, s) for r in S17.values() for s in r["searches"] if s["method"] == "opro_dedup" and s.get("evals") == 10]}
    clear = {"opro_dedup": S17["clear_a0_p15"]["recognizers"]["arcface"]}
    for m in ("sweep", "bisect", "tpe_seeded"):
        meth[m] = [(r, s) for r in S18.values() for s in r["searches"] if s["method"] == m]
        clear[m] = S18["clear_a0_p15"]["recognizers"]["arcface"]
    print(f"\n### {lab}")
    for att in ("raw_clear", "trained"):
        for m, rs in meth.items():
            e = np.array([(1 - s["recall"]) * clear[m][att]["acc"] + s["recall"] * r["recognizers"]["arcface"][att]["acc"] for r, s in rs])
            u = np.array([r["utility"] for r, s in rs])
            parts = [f"re-ID mean {100 * e.mean():.1f}% (min {100 * e.min():.1f}%), U {u.mean():.3f}"]
            for cap in (0.05, 0.10, 0.20):
                ok = e <= cap
                parts.append(f"<= {int(cap * 100)}%: {ok.sum()}/{len(e)}" + (f" U {u[ok].mean():.3f}" if ok.any() else ""))
            print(f"{att:9s} {m:10s} " + " | ".join(parts))
