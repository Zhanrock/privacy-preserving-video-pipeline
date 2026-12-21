"""
analyze_21a.py -- registered analysis of run 2026-12-21-a (review S3: re-ID cap inside the objective)
=====================================================================================================
Inputs: results/2026-12-21-a (tpe_seeded_capped_trained, bisect_capped_trained: utility maximized under a
search-time end-to-end re-ID cap, trained attacker) and results/2026-12-17-a (tpe_trained and
random_matched_trained: the same trained attacker, privacy x utility objective; same start seeds 2600 + r
and TPE seeds 600 + r).

Per search (repeat r, scale): capped utility = the highest utility among its 20 evaluations whose search-time
end-to-end re-ID is at most the cap (0.10); a search with no such evaluation is infeasible and counts 0.

PRIMARY (per scale, 10 paired repeats): capped utility of tpe_seeded_capped_trained against tpe_trained,
one-sided Wilcoxon signed-rank (zero differences dropped, "wilcox"); p < 0.05 -> "putting the cap in the
objective finds more utility under the cap than selecting it afterwards from a P x U search" at that scale;
otherwise no such claim. Reported whatever it shows: feasibility counts, mean capped utility of all four
methods, the same at cap 0.20, and the P x U of each capped winner.

Usage: python scripts/analyze_21a.py [results/2026-12-21-a] [results/2026-12-17-a]
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np
from scipy.stats import wilcoxon

NEW = sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-21-a"
OLD = sys.argv[2] if len(sys.argv) > 2 else "results/2026-12-17-a"
CAP = 0.10


def runs(folder, method, scale):
    out = {}
    for f in glob.glob(f"{folder}/{method}_x{scale}_r*.json"):
        d = json.load(open(f))
        if "iterations" in d:
            out[int(f.rsplit("_r", 1)[1].split(".")[0])] = d
    return out


def capped_best(d, cap):
    """(utility, P x U, re-ID) of the best feasible evaluation, or (0, nan, nan) if none."""
    best = (0.0, float("nan"), float("nan"))
    for it in d["iterations"]:
        e2e = it["reid"]["end_to_end_reid"]
        u = it["measured"]["utility_score"]
        if e2e <= cap and (np.isnan(best[1]) or u > best[0]):
            best = (u, it["measured"]["privacy_score"] * u, e2e)
    return best


def main():
    methods = [(NEW, "tpe_seeded_capped_trained"), (NEW, "bisect_capped_trained"),
               (OLD, "tpe_trained"), (OLD, "random_matched_trained")]
    for scale in ("1", "0.3"):
        print(f"\n## scale {scale}")
        table = {m: runs(f, m, scale) for f, m in methods}
        for cap in (CAP, 0.20):
            print(f"cap {cap:.2f}:")
            for _, m in methods:
                rows = [capped_best(d, cap) for d in table[m].values()]
                if not rows:
                    print(f"  {m}: no files")
                    continue
                feas = sum(1 for r in rows if not np.isnan(r[1]))
                u = np.mean([r[0] for r in rows])
                pxu = np.nanmean([r[1] for r in rows]) if feas else float("nan")
                print(f"  {m}: feasible {feas}/{len(rows)}, mean capped U {u:.3f}, mean P x U of feasible winners {pxu:.3f}")
        a, b = table["tpe_seeded_capped_trained"], table["tpe_trained"]
        pairs = sorted(set(a) & set(b))
        x = np.array([capped_best(a[r], CAP)[0] for r in pairs])
        y = np.array([capped_best(b[r], CAP)[0] for r in pairs])
        if len(pairs) and np.any(x != y):
            p = wilcoxon(x, y, alternative="greater", zero_method="wilcox").pvalue
        else:
            p = float("nan")
        verdict = "cap in the objective helps" if p < 0.05 else "no claim"
        print(f"PRIMARY ({len(pairs)} pairs): capped tpe_seeded {x.mean():.3f} vs tpe_trained (P x U, capped afterwards) "
              f"{y.mean():.3f}, one-sided Wilcoxon p {p:.4f} -> {verdict}")


if __name__ == "__main__":
    main()
