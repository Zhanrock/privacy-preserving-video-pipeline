"""
analyze_29a.py -- pre-registered analysis for 2026-12-29-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_29a.py results
Are the paper's ArcFace numbers, which all come from a linear (LDA) head on frozen ArcFace, close to what a fine-tuned
ArcFace achieves? 29-a fine-tunes the converted buffalo_l ArcFace (its fourth stage and output layers) on anonymized and
clear photos of one fold of the 1,680 LFW people and identifies the other fold (eval_finetuned_arcface.py), for the six
settings of 25-b at both sizes. a_ft = ft_both accuracy (mean over folds and people, detector misses not excluded, as in
21-b, 23-a and 25-b); a_lda = frozen-ArcFace LDA head ("trained") on the same people and crops in the same job.
PRIMARY (per size; mean over the five non-clear settings of a_ft - a_lda):
  >= +0.05 -> "fine-tuning makes ArcFace stronger than its linear head; the paper's ArcFace rates are lower bounds";
  <= +0.01 -> "fine-tuning adds little over ArcFace's linear head"; otherwise no qualitative claim.
SECONDARY (29 px, pixelate_r7_p8, the cap setting of 21-b / 23-a, held against fine-tuned FaceNet in 25-b):
  a_ft <= 0.12 -> "the 29 px cap setting holds against a fine-tuned ArcFace";
  a_ft > 0.20 -> "a fine-tuned ArcFace defeats the 29 px cap setting"; otherwise no qualitative claim.
Reported whatever they show: every setting, size and gallery variant (ft_clear, ft_matched, ft_both, and their union,
marked as a best-of-three); the ratio a_ft / a_lda per setting; each fold's a_ft and lift separately (review 3 asks
whether the multiplier is stable); re-detection; epochs run; 25-b's fine-tuned FaceNet for the same keys and the union of
the two fine-tuned attackers (marked as such). A job that stopped early on time is reported, and its a_ft is called a
lower bound; if any of the five non-clear jobs of a size stopped early and the primary lift is below +0.05, that size
gets no claim of "adds little".
Sanity (asserted): re-detection equals 25-b's for the same key within 0.002 (same anonymization and detection code);
the frozen-ArcFace LDA accuracy equals 21-b's ArcFace "trained" accuracy within 0.005 where 21-b has the key; the
converted network matched onnxruntime (onnx_max_diff < 1e-3).
"""
import glob
import json
import sys

import numpy as np

KEYS = ("clear_a0_p15", "gaussian_r70_p15", "pixelate_r7_p8", "gaussian_r50_p8", "pixelate_r10_p0", "pixelate_r12_p0")


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def load(root, run="2026-12-29-a", method="finetuned_arcface", base="frozen_arcface"):
    """{(scale, key): row}; row has a_ft, a_lda, per-fold values, variants, union, U, epochs, complete, hits."""
    out = {}
    for f in sorted(glob.glob(f"{root}/{run}/{method}_x*_r*.json")):
        x = json.load(open(f))
        if "setting" not in x:                        # an empty part
            continue
        n = x["n_people"]
        folds = np.array(x["folds"])
        hv = {k: np.array([unpack(s, n) for s in v["hits"]]) for k, v in x["finetuned"].items()}
        lda = np.array([unpack(s, n) for s in x[base]["trained"]["hits"]])
        out[(x["reid_scale"], x["setting"])] = {
            "a_ft": float(hv["ft_both"].mean()), "a_lda": x[base]["trained"]["acc"],
            "fold_ft": [float(hv["ft_both"][:, folds == k].mean()) for k in (0, 1)],
            "fold_lda": [float(lda[:, folds == k].mean()) for k in (0, 1)],
            "variants": {k: float(v.mean()) for k, v in hv.items()},
            "union": float(np.logical_or.reduce(list(hv.values())).mean()), "U": x["utility"],
            "epochs": [t["epochs_run"] for t in x["train"]], "complete": x["complete"], "n": n,
            "hits": hv["ft_both"], "onnx_max_diff": x.get("onnx_max_diff", 0.0)}
    return out


def primary(lift, all_complete=True):
    if lift >= 0.05:
        return "fine-tuning makes ArcFace stronger than its linear head; the paper's ArcFace rates are lower bounds"
    if lift <= 0.01:
        return "fine-tuning adds little over ArcFace's linear head" if all_complete else "no qualitative claim (jobs stopped early)"
    return "no qualitative claim"


def secondary(a):
    if a <= 0.12:
        return "the 29 px cap setting holds against a fine-tuned ArcFace"
    return "a fine-tuned ArcFace defeats the 29 px cap setting" if a > 0.20 else "no qualitative claim"


def lift(R, scale):
    rows = [R[(scale, k)] for k in KEYS[1:] if (scale, k) in R]
    d = [r["a_ft"] - r["a_lda"] for r in rows]
    return (float(np.mean(d)) if d else float("nan")), len(d), all(r["complete"] for r in rows)


def arcface_21b(root, scale):
    """{key: ArcFace trained acc} from 21-b."""
    out = {}
    for f in glob.glob(f"{root}/2026-12-21-b/*_x{scale:g}_r*.json"):
        for r in json.load(open(f)).get("results", []):
            if "arcface" in r.get("recognizers", {}):
                out[r["key"]] = r["recognizers"]["arcface"]["trained"]["acc"]
    return out


def main(root="results"):
    R = load(root)
    assert R, "no 29-a results"
    F = load(root, "2026-12-25-b", "finetuned_attacker", "frozen_facenet")
    for scale in (0.3, 1.0):
        E = arcface_21b(root, scale)
        print(f"\n## scale {scale}")
        for k in KEYS:
            r = R.get((scale, k))
            if r is None:
                print(f"{k}: MISSING")
                continue
            assert r["onnx_max_diff"] < 1e-3, ("sanity: converted ArcFace differs from onnxruntime", k)
            note = "" if r["complete"] else "  (stopped early on time: lower bound)"
            ratio = r["a_ft"] / r["a_lda"] if r["a_lda"] > 0 else float("inf")
            print(f"{k:18s} U {r['U']:.3f}  ft_both {r['a_ft']:.3f}  lda(ArcFace) {r['a_lda']:.3f}  ratio {ratio:.2f}  "
                  + " ".join(f"{v}={a:.3f}" for v, a in r["variants"].items() if v != "ft_both")
                  + f"  best-of-three {r['union']:.3f}  epochs {r['epochs']}{note}")
            print(f"    folds: ft_both {r['fold_ft'][0]:.3f} / {r['fold_ft'][1]:.3f}, lda {r['fold_lda'][0]:.3f} / {r['fold_lda'][1]:.3f}")
            f = F.get((scale, k))
            if f is not None:
                assert abs(f["U"] - r["U"]) <= 0.002, ("sanity: re-detection differs from 25-b", k, f["U"], r["U"])
                both = float(np.logical_or(f["hits"], r["hits"]).mean())
                print(f"    25-b fine-tuned FaceNet ft_both {f['a_ft']:.3f}; either fine-tuned attacker (union) {both:.3f}")
            if k in E:
                assert abs(E[k] - r["a_lda"]) <= 0.005, ("sanity: frozen ArcFace LDA differs from 21-b", k, E[k], r["a_lda"])
                print(f"    21-b ArcFace linear head {E[k]:.3f}")
        li, m, complete = lift(R, scale)
        for fold in (0, 1):
            d = [R[(scale, k)]["fold_ft"][fold] - R[(scale, k)]["fold_lda"][fold] for k in KEYS[1:] if (scale, k) in R]
            print(f"  fold {fold}: mean lift {np.mean(d):+.3f}" if d else f"  fold {fold}: no rows")
        print(f"PRIMARY ({scale}): mean lift over {m} settings {li:+.3f} -> {primary(li, complete)}")
    p = R.get((0.3, "pixelate_r7_p8"))
    if p:
        print(f"\nSECONDARY (29 px, pixelate_r7_p8): ft_both {p['a_ft']:.3f} -> {secondary(p['a_ft'])}"
              + ("" if p["complete"] else " (job stopped early: lower bound)"))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["results"]))
