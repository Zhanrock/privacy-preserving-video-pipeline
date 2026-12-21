"""
analyze_21b.py -- pre-registered analysis for 2026-12-21-b (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_21b.py results [--run 2026-12-21-b]
Review S3: how much utility is left under a re-identification cap, on all 1,680 LFW people and for people the setting
was not chosen on? Settings: strength_grid() in eval_scaled.py (no setting comes from a search).
  a = trained-attacker accuracy on anonymized faces (ArcFace, gallery of about 840), U = re-detection rate.
  Detector misses are NOT in a. They are added only in the "end to end" lines, e = (1 - r) * clear + r * a, with
  RetinaFace's recall at 0.5: 0.9605 for 96 px (17-a, faces >= 40 px) and 0.9093 for 29 px (19-a, faces 20-39 px).
Split-half: 200 random halves of the people (seed 0). On half A take the setting with the highest U among those with
a <= cap; report its U and a on half B. If no setting is feasible on half A, U = 0 and a is missing for that split.
PRIMARY, per size, cap 0.10 (mean over splits, half B):
  U >= 0.50 and a <= 0.12 -> "a useful blur or pixelation setting under the cap exists at this size";
  U < 0.20                -> "no blur or pixelation setting under the cap keeps faces detectable at this size";
  otherwise reported without a qualitative claim.
Reported whatever they show: caps 0.05 and 0.20, per family, settings chosen, the same caps on e instead of a.
The solid mask is scored for reference and is not a candidate.
"""
import glob
import json
import sys
from collections import Counter

import numpy as np

SPLITS, SEED, PRIMARY = 200, 0, 0.10
RECALL = {"1": 0.9605, "0.3": 0.9093}


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def load(pattern):
    files = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    n = files[0]["n_people"]
    out = {}
    for x in files:
        for r in x["results"]:
            out[r["key"]] = {"method": r["spec"]["method"], "det": np.mean([unpack(s, n) for s in r["found"]], 0),
                             "a": np.mean([unpack(s, n) for s in r["recognizers"]["arcface"]["trained"]["hits"]], 0)}
    assert len(out) == files[0]["n_settings_total"], (len(out), files[0]["n_settings_total"])
    return n, out


def split_half(S, keys, n, cap, risk):
    """Rows (U on half B, risk on half B, key) of the setting chosen on half A; (0, nan, None) if none is feasible."""
    rng = np.random.default_rng(SEED)
    A, U = (np.array([S[k][f] for k in keys]) for f in ("a", "det"))
    rows = []
    for _ in range(SPLITS):
        half = np.zeros(n, bool)
        half[rng.permutation(n)[: n // 2]] = True
        ok = risk(A[:, half].mean(1)) <= cap
        if not ok.any():
            rows.append((0.0, np.nan, None))
            continue
        i = int(np.argmax(np.where(ok, U[:, half].mean(1), -1)))
        rows.append((U[i, ~half].mean(), risk(A[i, ~half].mean()), keys[i]))
    return rows


def verdict(u, a):
    if u >= 0.50 and a <= 0.12:
        return "a useful setting under the cap exists"
    return "no setting under the cap keeps faces detectable" if u < 0.20 else "no qualitative claim"


def line(rows):
    u = np.mean([r[0] for r in rows])
    ok = [r[1] for r in rows if r[2]]
    a = float(np.mean(ok)) if ok else float("nan")
    return u, a, f"feasible {len(ok)}/{len(rows)}, half-B U {u:.3f}, half-B risk {a:.3f}, chosen " + \
        ", ".join(f"{k} {v}" for k, v in Counter(r[2] for r in rows if r[2]).most_common(3))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = (args[0] if args else "results").rstrip("/")
    run = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else "2026-12-21-b"
    for lab, sc in (("96 px", "1"), ("29 px", "0.3")):
        n, S = load(f"{d}/{run}/scaled_grid_x{sc}_r*.json")
        clear, r = S["clear_a0_p15"]["a"].mean(), RECALL[sc]
        fam = {"all": [k for k in S if S[k]["method"] in ("gaussian", "pixelate")]}
        fam |= {m: [k for k in S if S[k]["method"] == m] for m in ("gaussian", "pixelate")}
        print(f"\n## {lab}: {n} people, {len(fam['all'])} candidates, clear trained {clear:.3f}, solid mask "
              + ", ".join(f"a {v['a'].mean():.3f} U {v['det'].mean():.3f}" for v in S.values() if v["method"] == "solid"))
        for name, risk in (("anonymized faces (a)", lambda a: a), (f"end to end (recall {r})", lambda a: (1 - r) * clear + r * a)):
            for cap in (0.05, 0.10, 0.20):
                for m, keys in fam.items():
                    u, a, text = line(split_half(S, keys, n, cap, risk))
                    if name.startswith("anon") and cap == PRIMARY and m == "all":
                        print(f"PRIMARY {text} -> {verdict(u, a)}")
                    else:
                        print(f"{name}, cap {cap:.2f}, {m}: {text}")
        print("all settings (a, U): " + "; ".join(f"{k} {S[k]['a'].mean():.3f} {S[k]['det'].mean():.3f}" for k in fam["all"]))


if __name__ == "__main__":
    main()
