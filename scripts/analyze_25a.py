"""
analyze_25a.py -- pre-registered analysis for 2026-12-25-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_25a.py results
Reads committed results only (20-a and 25-a).
Mock review 2, S1: is the person-detection cost of 19-b / 20-a (YOLOX keeps 0.66 of person boxes under tuned settings,
0.885 for people with no anonymized face) an artefact of the padding around small faces?
Variants (same 366 WIDER val images, same 103 settings, same detectors as 20-a):
  pad0        every annotated face >= 8 px anonymized with padding 0
  padrel      padding round(0.15 * face width)
  pad0_min20  padding 0, only faces >= 20 px anonymized (smaller faces left clear)
PRIMARY (YOLOX, tuned settings = settings with at least one search, mean overall agreement, pad0):
  >= 0.85 -> "the person-detection cost is mostly the padding" (the 4.6 claim must change);
  <= 0.75 -> "the person-detection cost remains without padding" (the 4.6 claim stands, with padding 0 reported);
  otherwise no qualitative claim.
SECONDARY (YOLOX, tuned, pad0, bin "none" = person boxes with no anonymized face centre inside):
  >= 0.95 -> "the loss on people without an anonymized face comes from the padding"; < 0.90 -> "it remains without padding";
  otherwise no claim.
Reported whatever they show: padrel and pad0_min20 overall and by bin; the three defaults; the solid mask in each variant
(blur-over-mask gap = tuned mean - solid); HOG; count ratios.
Sanity: clear agreement 1.0; the same setting keys as 20-a; the same number of YOLOX reference boxes as 20-a (1265).
"""

import glob
import json
import sys

import numpy as np

D = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
BINS = ("none", "small", "mid", "large")
DEFAULTS = {"gaussian_r70_p15", "pixelate_r8_p15", "gaussian_r100_p25"}


def rows(pattern):
    files = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    return files, {r["key"]: r for x in files for r in x["results"]}


def mean_bin(rs, k, b):
    v = [r["person"][k]["agreement_bins"][b] for r in rs if r["person"][k]["agreement_bins"][b] is not None]
    return float(np.mean(v)) if v else float("nan")


def verdict_primary(m):
    return ("the person-detection cost is mostly the padding" if m >= 0.85 else
            "the person-detection cost remains without padding" if m <= 0.75 else "no qualitative claim")


def verdict_secondary(m):
    return ("the loss on people without an anonymized face comes from the padding" if m >= 0.95 else
            "it remains without padding" if m < 0.90 else "no claim")


def main():
    f20, R20 = rows(f"{D}/2026-12-20-a/person_utility_bins_x1_r*.json")
    variants = {"own (20-a)": (f20, R20)}
    for v in ("pad0", "padrel", "pad0_min20"):
        variants[v] = rows(f"{D}/2026-12-25-a/person_{v}_x1_r*.json")
    for v, (files, R) in variants.items():
        h = files[0]
        assert set(R) == set(R20), f"{v}: setting keys differ from 20-a"
        assert all(abs(R["clear_a0_p15"]["person"][k]["agreement"] - 1.0) < 1e-9 for k in h["detectors"]), v
        print(f"\n## {v}: pad {h.get('pad_mode', 'own')}, min face {h.get('min_anon_face', 8)}, {h['n_images']} images, "
              f"{h['n_faces']} anonymized faces, reference {h['n_ref']}, bins {h['bins_ref']}")
        if v != "own (20-a)":
            assert h["n_ref"] == f20[0]["n_ref"], "reference boxes differ from 20-a"
        groups = {"tuned": [r for r in R.values() if r["searches"]],
                  "defaults": [r for k, r in R.items() if k in DEFAULTS],
                  "solid": [r for k, r in R.items() if k.startswith("solid")]}
        for k in h["detectors"]:
            for g, rs in groups.items():
                if not rs:
                    continue
                a = float(np.mean([r["person"][k]["agreement"] for r in rs]))
                c = float(np.mean([r["person"][k]["count_ratio"] for r in rs]))
                line = (f"{k:5s} {g:8s} n {len(rs):3d}: agree {a:.3f} (min {min(r['person'][k]['agreement'] for r in rs):.3f}), "
                        f"count {c:.3f}, " + ", ".join(f"{b} {mean_bin(rs, k, b):.3f}" for b in BINS))
                if v == "pad0" and k == "yolox" and g == "tuned":
                    line += f"\n      PRIMARY -> {verdict_primary(a)}\n      SECONDARY -> {verdict_secondary(mean_bin(rs, k, 'none'))}"
                print(line)
            t = np.mean([r["person"][k]["agreement"] for r in groups["tuned"]])
            s = np.mean([r["person"][k]["agreement"] for r in groups["solid"]]) if groups["solid"] else float("nan")
            print(f"{k:5s} blur-over-mask gap (tuned - solid): {t - s:+.3f}")


if __name__ == "__main__":
    main()
