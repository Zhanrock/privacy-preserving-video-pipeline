"""
analyze_19b.py -- pre-registered analysis of run 2026-12-19-b (person-level utility, mock review 1 M4), written before the run
=============================================================================================================================
    python scripts/analyze_19b.py results
PRIMARY: mean person-detection agreement (YOLOX-S; HOG if YOLOX is missing or fails its self-check) over the tuned settings
(best configuration of a search in 2026-12-16-a or 2026-12-18-a) and, separately, over the three practitioner defaults.
Rule per group: >= 0.95 -> the paper may say person detection is essentially unchanged by face anonymization;
< 0.90 -> the paper reports a person-level utility cost; otherwise the number is reported without a qualitative claim.
Self-check: YOLOX is used only if >= 50 % of its clear-image person boxes contain an annotated face centre.
Sanity: the clear row has agreement 1.0. Also reported: HOG, count ratios, the audit grid, the solid mask.
"""

import glob
import json
import sys

import numpy as np

D = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
DEFAULTS = ("gaussian_r70_p15", "pixelate_r8_p15", "gaussian_r100_p25")

files = [json.load(open(f)) for f in sorted(glob.glob(f"{D}/2026-12-19-b/person_utility_x1*_r*.json"))]
assert files and all(x["complete"] for x in files), [x.get("complete") for x in files]
h = files[0]
R = {r["key"]: r for x in files for r in x["results"]}
assert len(R) == h["n_settings_total"], (len(R), h["n_settings_total"])
chk = h.get("yolox_check")
use = "yolox" if "yolox" in h["detectors"] and chk and chk["with_face_centre"] >= 0.5 else "hog"
print(f"{h['n_images']} images, {h['n_faces']} faces anonymized; reference persons {h['n_ref']}; YOLOX check {chk}; primary detector {use}")
print("sanity clear: " + ", ".join(f"{k} {v['agreement']:.3f}" for k, v in R["clear_a0_p15"]["person"].items()))

groups = {"tuned": [r for r in R.values() if r["searches"]],
          "defaults": [R[k] for k in DEFAULTS if k in R],
          "audit": [r for r in R.values() if not r["searches"] and r["key"] not in DEFAULTS + ("clear_a0_p15",)]}
for g, rows in groups.items():
    for det in h["detectors"]:
        a = np.array([r["person"][det]["agreement"] for r in rows])
        c = np.array([r["person"][det]["count_ratio"] for r in rows])
        line = f"{g:8s} {det:5s} n {len(a)}: agreement mean {a.mean():.3f} (min {a.min():.3f}), count ratio {c.mean():.3f}"
        if det == use and g in ("tuned", "defaults"):
            v = a.mean()
            line += " PRIMARY -> " + ("essentially unchanged" if v >= 0.95 else "person-level utility cost" if v < 0.90 else
                                      "report the number only")
        print(line)
print("per audit setting / default:")
for r in groups["defaults"] + groups["audit"]:
    print(f"  {r['key']:20s} " + " | ".join(f"{k} {v['agreement']:.3f} / {v['count_ratio']:.3f}" for k, v in r["person"].items()))
