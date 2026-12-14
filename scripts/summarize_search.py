"""
summarize_search.py -- compare TextGrad runs against random search on equal budgets
====================================================================================
Called by notebooks/privgrad_kaggle.ipynb after the runs, and by hand on a
downloaded results folder. Reads every *.json in --dir written by
textgrad_pipeline_v2.py (--out) and random_search_baseline.py.

For each face scale and method it reports, after k evaluations: the best
privacy x utility, and the hypervolume of the (privacy, utility) points found
so far (reference point (0, 0); higher = a better privacy/utility frontier).
Every run starts from the same initial config, scored once in the random runs.
Writes summary.md and summary.png into --dir.

Usage:
    python scripts/summarize_search.py --dir outputs/search_2026-12-14
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def hypervolume(points) -> float:
    pts = sorted(points, key=lambda p: -p[0])
    hv, best_u = 0.0, 0.0
    for i, (p, u) in enumerate(pts):
        best_u = max(best_u, u)
        nxt = pts[i + 1][0] if i + 1 < len(pts) else 0.0
        hv += (p - nxt) * best_u
    return hv


def points(run) -> list:
    return [(it["measured"]["privacy_score"], it["measured"]["utility_score"]) for it in run["iterations"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args()

    runs = defaultdict(list)  # (method, scale) -> list of point lists
    initial = {}
    own_start = set()
    for f in sorted(args.dir.glob("*.json")):
        r = json.loads(f.read_text())
        if "iterations" not in r or not r["iterations"]:
            continue
        if r.get("method") == "random_search":
            scale = r["reid_scale"]
            pts = points(r)
            initial[scale] = pts[0]
            runs[("random", scale)].append(pts)
        else:
            reid = r["iterations"][0].get("reid") or {}
            scale = r.get("reid_scale", reid.get("scale", 1.0))
            pts = points(r)
            if r.get("start_seed") is not None:  # own random start (plans from 2026-12-14): prepend it
                ini = r["initial"]
                pts = [(ini["privacy_score"], ini["utility_score"])] + pts
                own_start.add(r.get("method", "textgrad"))
            runs[(r.get("method", "textgrad"), scale)].append(pts)

    lines = ["| scale | method | runs | evals | best P×U (mean ± sd) | hypervolume (mean ± sd) |",
             "|---|---|---|---|---|---|"]
    curves = {}
    for (method, scale), all_pts in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if method != "random" and method not in own_start and scale in initial:
            all_pts = [[initial[scale]] + p for p in all_pts]
        k = min(len(p) for p in all_pts)
        bp = np.array([[max(a * b for a, b in p[:i + 1]) for i in range(k)] for p in all_pts])
        hv = np.array([[hypervolume(p[:i + 1]) for i in range(k)] for p in all_pts])
        curves[(method, scale)] = hv
        lines.append(f"| {scale:g} | {method} | {len(all_pts)} | {k - 1} | "
                     f"{bp[:, -1].mean():.3f} ± {bp[:, -1].std():.3f} | "
                     f"{hv[:, -1].mean():.3f} ± {hv[:, -1].std():.3f} |")
    (args.dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    scales = sorted({s for _, s in curves})
    fig, axes = plt.subplots(1, len(scales), figsize=(5 * len(scales), 3.5), squeeze=False)
    for ax, s in zip(axes[0], scales):
        for method, color in (("textgrad", "#d9822b"), ("textgrad_compact", "#2a6fdb"), ("opro", "#7b3fbf"),
                              ("random", "#888888"), ("random_matched", "#444444"), ("tpe", "#2ca02c")):
            if (method, s) not in curves:
                continue
            hv = curves[(method, s)]
            x = np.arange(hv.shape[1])
            ax.plot(x, hv.mean(0), color=color, label=method)
            ax.fill_between(x, hv.mean(0) - hv.std(0), hv.mean(0) + hv.std(0), color=color, alpha=0.2)
        ax.set_title(f"face scale {s:g}")
        ax.set_xlabel("evaluations")
        ax.set_ylabel("hypervolume (privacy × utility)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.dir / "summary.png", dpi=120)


if __name__ == "__main__":
    main()
