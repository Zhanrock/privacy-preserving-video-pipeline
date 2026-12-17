"""
analyze_scaled.py -- pre-registered analysis of runs 2026-12-17-a and 2026-12-17-b
==================================================================================
    python scripts/analyze_scaled.py results
Reads committed results only. Blocks:
  1. scaled (17-b): best-of-20 configurations of run 2026-12-16-a on all LFW people, per recognizer and attacker
  2. searches against the trained attacker (17-a), free methods
  3. detector recall on all of WIDER FACE val (17-a) against the 30-image sample used in the searches
P is privacy_pipeline's end-to-end privacy with that recognizer's clear-face rate and the gallery's own chance level.
"""

import glob
import json
import sys

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

D = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
SC = (("96 px", "1"), ("29 px", "0.3"))
METHODS = ("opro_explore", "tpe", "tpe_nohaar", "lhs", "random_matched")
ATT = ("raw_clear", "raw_matched", "raw_clear_half", "trained")
rng = np.random.default_rng(0)


def load(f):
    return json.load(open(f))


def mw(a, b, alt="greater"):
    return mannwhitneyu(a, b, alternative=alt).pvalue


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def privacy(acc, clear, recall, chance):
    e = (1 - recall) * clear + recall * acc
    return float(np.clip(1 - (e - chance) / (clear - chance), 0, 1))


def full_recall():
    out = {}
    for i in range(3):
        x = load(f"{D}/2026-12-17-a/recall_full_x1_r{i}.json")
        c = {k: v["overall_recall"] for k, v in x["curve"].items()}
        out[x["detector"]] = (lambda t, c=c: c["any"]) if "any" in c else \
            (lambda t, c=c: float(np.interp(t, [float(k) for k in c], list(c.values()))))
    return out


RF = full_recall()
print("## 1. Best-of-20 configurations of 2026-12-16-a on all LFW people")
for lab, sc in SC:
    files = [load(f) for f in sorted(glob.glob(f"{D}/2026-12-17-b/scaled_x{sc}_r*.json"))]
    assert len(files) == 10 and all(x["complete"] for x in files)
    n = files[0]["n_people"]
    S = {r["key"]: r for x in files for r in x["results"]}
    assert len(S) == files[0]["n_settings_total"]
    clear = S["clear_a0_p15"]["recognizers"]
    runs = [(r, s) for r in S.values() for s in r["searches"]]
    print(f"\n### {lab}: {n} people, {len(S)} settings, {len(runs)} searches")
    for rec in clear:
        for att in ATT:
            ch = (2 if att in ("raw_clear_half", "trained") else 1) / n

            def pu(r, s, recall=None):
                rr = s["recall"] if recall is None else recall
                return r["utility"] * privacy(r["recognizers"][rec][att]["acc"], clear[rec][att]["acc"], rr, ch)

            v = {m: np.array([pu(r, s) for r, s in runs if s["method"] == m]) for m in METHODS}
            acc = {m: np.mean([r["recognizers"][rec][att]["acc"] for r, s in runs if s["method"] == m]) for m in METHODS}
            o = v["opro_explore"]
            print(f"{rec:8s} {att:15s} " + " | ".join(
                f"{m} {x.mean():.3f} re-ID {100 * acc[m]:.1f}" + ("" if m == "opro_explore" else f" p {mw(o, x):.4f}") for m, x in v.items()))
            if (rec, att) in (("arcface", "raw_clear"), ("arcface", "trained")):
                print(f"{'':8s} sd, worst, two-sided p, utility: " + " | ".join(
                    f"{m} {x.std(ddof=1):.3f} {x.min():.3f} {mw(o, x, 'two-sided'):.4f} "
                    f"{np.mean([r['utility'] for r, s in runs if s['method'] == m]):.3f}" for m, x in v.items()))
                w = {m: np.array([pu(r, s, RF[s["detector"]](s["conf"])) for r, s in runs if s["method"] == m]) for m in METHODS}
                print(f"{'':8s} same, full WIDER recall: " + " | ".join(
                    f"{m} {x.mean():.3f}" + ("" if m == "opro_explore" else f" p {mw(w['opro_explore'], x):.4f}") for m, x in w.items()))
    old = np.array([s["privacy_score"] * s["utility_score"] for _, s in runs])
    new = np.array([r["utility"] * privacy(r["recognizers"]["arcface"]["raw_clear"]["acc"], clear["arcface"]["raw_clear"]["acc"],
                                           s["recall"], 1 / n) for r, s in runs])
    print(f"rank correlation of P.U, 100 people against {n}: {spearmanr(old, new)[0]:.3f}; mean {old.mean():.3f} -> {new.mean():.3f}")
    good = [(r, s) for (r, s), q in zip(runs, old) if q > .6]
    print(f"tuned settings (P.U above 0.6 in the search, {len(good)} searches), mean re-ID with 95 % bootstrap interval over people:")
    for rec in clear:
        for att in ATT:
            h = np.mean([np.mean([unpack(x, n) for x in r["recognizers"][rec][att]["hits"]], 0) for r, _ in good], 0)
            b = [h[rng.integers(0, n, n)].mean() for _ in range(2000)]
            print(f"  {rec:8s} {att:15s} {100 * h.mean():.1f} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]")
    for fam in ("gaussian", "pixelate"):
        g = [r for r, _ in good if r["spec"]["method"] == fam]
        if g:
            print(f"  {fam}, {len(g)} searches: " + " | ".join(
                f"{rec} clear {100 * np.mean([r['recognizers'][rec]['raw_clear']['acc'] for r in g]):.1f} trained "
                f"{100 * np.mean([r['recognizers'][rec]['trained']['acc'] for r in g]):.1f}" for rec in clear))
    print("audit settings, %: detected; per recognizer clear / matched / trained")
    for k, r in S.items():
        if not r["searches"]:
            print(f"  {k:22s} {100 * r['utility']:5.1f} " + " ; ".join(
                rec + " " + " / ".join(f"{100 * r['recognizers'][rec][a]['acc']:.1f}" for a in ("raw_clear", "raw_matched", "trained")) for rec in clear))

print("\n## 2. Free searches scored by the better of the plain and the trained attacker (2026-12-17-a), 10 repeats")
for lab, sc in SC:
    C = {}
    for m in ("random_matched_trained", "tpe_trained", "tpe_nohaar_trained"):
        R = [load(f) for f in sorted(glob.glob(f"{D}/2026-12-17-a/{m}_x{sc}_r*.json"))]
        q = lambda z: z["privacy_score"] * z["utility_score"]
        C[m] = np.array([np.maximum.accumulate([q(r["initial"])] + [q(i["measured"]) for i in r["iterations"]]) for r in R])
        best = [max(r["iterations"], key=lambda i: q(i["measured"])) for r in R]
        print(lab, m, " ".join(f"@{t} {C[m][:, t].mean():.3f} +- {C[m][:, t].std(ddof=1):.3f} (worst {C[m][:, t].min():.3f})" for t in (5, 10, 20)),
              f"re-ID of best {100 * np.mean([b['reid']['attack_acc'] for b in best]):.1f}",
              f"pixelate {sum(b['reid']['spec']['method'] == 'pixelate' for b in best)}/{len(best)}",
              f"median s/eval {np.median([i['duration_seconds'] for r in R for i in r['iterations']]):.0f}")
    print(lab, "tpe_nohaar against random, one-sided p", round(mw(C["tpe_nohaar_trained"][:, 20], C["random_matched_trained"][:, 20]), 4),
          "tpe against random", round(mw(C["tpe_trained"][:, 20], C["random_matched_trained"][:, 20]), 4))

print("\n## 3. Recall: 30-image sample against all usable WIDER FACE val images")
seen = {}
for f in glob.glob(f"{D}/2026-12-16-*/*_r*.json"):
    r = load(f)
    if isinstance(r, dict) and "iterations" in r:
        for i in r["iterations"]:
            d = i["detector_spec"]
            seen.setdefault((d["detector_type"], d["conf_threshold"]), i["measured"]["recall"])
for det in RF:
    c = sorted((t, v) for (d, t), v in seen.items() if d == det)
    diff = [(abs(v - RF[det](t)), t, v, RF[det](t)) for t, v in c]
    print(det, f"{len(c)} thresholds, largest difference {max(diff)[0]:.3f} at {max(diff)[1]} ({max(diff)[2]:.3f} sample, {max(diff)[3]:.3f} full)")
for lab, sc in SC:
    used = [(s["detector"], s["conf"], s["recall"], RF[s["detector"]](s["conf"])) for f in sorted(glob.glob(f"{D}/2026-12-17-b/scaled_x{sc}_r*.json"))
            for r in load(f)["results"] for s in r["searches"] if s["method"] == "opro_explore"]
    print(lab, "proposer's best configurations: largest recall difference", round(max(abs(a - b) for *_, a, b in used), 3), sorted({(d, c) for d, c, *_ in used}))
