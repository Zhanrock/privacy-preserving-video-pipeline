"""
analyze_25b.py -- pre-registered analysis for 2026-12-25-b (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_25b.py results
Is the trained linear head a fair stand-in for a strong attacker? 25-b fine-tunes FaceNet from repeat_2 upwards on
anonymized and clear photos of one fold of the 1,680 LFW people and identifies the other fold (eval_finetuned_attacker.py),
for six settings at both sizes. a_ft = ft_both accuracy (mean over folds and people, detector misses not excluded, as in
21-b / 23-a); a_lda = frozen-FaceNet LDA head ("trained") on the same people in the same job.
PRIMARY (29 px, pixelate_r7_p8, the cap setting chosen in 21-b and confirmed in 23-a):
  a_ft <= 0.12 -> "the 29 px cap setting holds against a fine-tuned attacker";
  a_ft > 0.20 -> "a fine-tuned attacker defeats the 29 px cap setting"; otherwise no qualitative claim.
SECONDARY (per size; mean over the five non-clear settings of a_ft - a_lda):
  >= +0.05 -> "fine-tuning makes the attacker stronger than the linear head; linear-head numbers are lower bounds";
  <= +0.01 -> "fine-tuning adds little over the linear head (FaceNet)"; otherwise no qualitative claim.
Reported whatever they show: every setting, size and gallery variant (ft_clear, ft_matched, ft_both, and their union, marked
as a best-of-three); re-detection; epochs run; the ArcFace / FaceNet / SFace / union linear-head numbers of 21-b and 23-a for
the same keys. A job that stopped early on time is reported, and its a_ft is called a lower bound.
Sanity: the frozen-FaceNet LDA accuracy in this run equals 23-a's FaceNet "trained" accuracy for the same key within 0.005
(same people, folds and head), and re-detection equals 21-b within 0.002, where 21-b / 23-a have the key.
"""
import glob
import json
import sys

import numpy as np

KEYS = ("clear_a0_p15", "gaussian_r70_p15", "pixelate_r7_p8", "gaussian_r50_p8", "pixelate_r10_p0", "pixelate_r12_p0")


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def load(root):
    """{(scale, key): row}; row has a_ft, a_lda, variants, union, U, epochs, complete."""
    out = {}
    for f in sorted(glob.glob(f"{root}/2026-12-25-b/finetuned_attacker_x*_r*.json")):
        x = json.load(open(f))
        if "setting" not in x:                        # an empty part
            continue
        n = x["n_people"]
        hv = {k: np.array([unpack(s, n) for s in v["hits"]]) for k, v in x["finetuned"].items()}
        out[(x["reid_scale"], x["setting"])] = {
            "a_ft": float(hv["ft_both"].mean()), "a_lda": x["frozen_facenet"]["trained"]["acc"],
            "variants": {k: float(v.mean()) for k, v in hv.items()},
            "union": float(np.logical_or.reduce(list(hv.values())).mean()), "U": x["utility"],
            "epochs": [t["epochs_run"] for t in x["train"]], "complete": x["complete"], "n": n}
    return out


def primary(a):
    if a <= 0.12:
        return "the 29 px cap setting holds against a fine-tuned attacker"
    return "a fine-tuned attacker defeats the 29 px cap setting" if a > 0.20 else "no qualitative claim"


def secondary(lift):
    if lift >= 0.05:
        return "fine-tuning makes the attacker stronger than the linear head; linear-head numbers are lower bounds"
    return "fine-tuning adds little over the linear head (FaceNet)" if lift <= 0.01 else "no qualitative claim"


def lift(R, scale):
    d = [R[(scale, k)]["a_ft"] - R[(scale, k)]["a_lda"] for k in KEYS[1:] if (scale, k) in R]
    return float(np.mean(d)) if d else float("nan"), len(d)


def earlier(root, scale):
    """{key: {recognizer: trained acc, 'U': re-detection}} from 21-b (ArcFace) and 23-a (FaceNet, SFace)."""
    out = {}
    for run in ("2026-12-21-b", "2026-12-23-a"):
        for f in glob.glob(f"{root}/{run}/*_x{scale:g}_r*.json"):
            x = json.load(open(f))
            for r in x.get("results", []):
                d = out.setdefault(r["key"], {})
                d["U_" + run] = r["utility"]
                for name, v in r["recognizers"].items():
                    d[name] = v["trained"]["acc"]
    return out


def main(root="results"):
    R = load(root)
    assert R, "no 25-b results"
    for scale in (0.3, 1.0):
        E = earlier(root, scale)
        print(f"\n## scale {scale}")
        for k in KEYS:
            r = R.get((scale, k))
            if r is None:
                print(f"{k}: MISSING")
                continue
            e = E.get(k, {})
            note = "" if r["complete"] else "  (stopped early on time: lower bound)"
            print(f"{k:18s} U {r['U']:.3f}  ft_both {r['a_ft']:.3f}  lda(FaceNet) {r['a_lda']:.3f}  "
                  + " ".join(f"{v}={a:.3f}" for v, a in r["variants"].items() if v != "ft_both")
                  + f"  best-of-three {r['union']:.3f}  epochs {r['epochs']}{note}")
            if e:
                print("    earlier linear heads: " + " ".join(f"{n}={e[n]:.3f}" for n in ("arcface", "facenet", "sface") if n in e))
                if "facenet" in e:
                    assert abs(e["facenet"] - r["a_lda"]) <= 0.005, ("sanity: LDA differs from 23-a", k, e["facenet"], r["a_lda"])
                if "U_2026-12-21-b" in e:
                    assert abs(e["U_2026-12-21-b"] - r["U"]) <= 0.002, ("sanity: re-detection differs from 21-b", k)
        li, m = lift(R, scale)
        print(f"SECONDARY ({scale}): mean lift over {m} settings {li:+.3f} -> {secondary(li)}")
    p = R.get((0.3, "pixelate_r7_p8"))
    if p:
        print(f"\nPRIMARY (29 px, pixelate_r7_p8): ft_both {p['a_ft']:.3f} -> {primary(p['a_ft'])}"
              + ("" if p["complete"] else " (job stopped early: lower bound)"))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
