"""
analyze_30d.py -- pre-registered analysis for 2026-12-30-d (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30d.py results
The video tests of 17-c, 20-b and 24-a again, on ChokePoint's full frames instead of its 96 x 96 crops, with the same rules and the same code
where possible. Attacker: ArcFace with the linear head on the aligned crop (aligned on the box where no face is found), frames.
PRIMARY 1 (per size): mean U over the distinct configurations tuned on LFW in 2026-12-16-a (at native size only those with face-relative strengths,
  because pixel strengths were chosen for 96 px faces): >= 0.50 -> "settings tuned on photos keep faces detectable on full video frames"; < 0.20 ->
  "they do not"; else no claim.
PRIMARY 2 (per size): rule of 17-c: Spearman correlation of trained re-ID, LFW against video, over the shared audit and tuned settings >= 0.8 -> carries over.
PRIMARY 3 (per size): rule of 20-b (tuning on the camera against tuning on LFW, split halves of the people).
PRIMARY 4 (per size): secondary rule of 24-a (the most useful grid setting under a 10 % cap, split halves of the people).
PRIMARY 5 (per size): primary 2 of 30-c, whose control was cut off by the time limit: wide(bgonly_q60) >= half of wide(blackbox_q25).
"""
import contextlib
import glob
import io
import json
import re
import sys

import numpy as np
from scipy.stats import spearmanr

import analyze_24a as g24


def files(root, sc, kind):
    out = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/2026-12-30-d/r30d_x{sc}_r*.json"), key=lambda f: int(f.rsplit("_r", 1)[1][:-5]))]
    return [x for x in out if x.get("sweep") == kind]


def main(root="results"):
    argv = sys.argv
    sys.argv = ["analyze_20b.py", root]
    import analyze_20b as g20
    sys.argv = argv
    for sc in ("1", "0.3"):
        A, G = files(root, sc, "candidates"), files(root, sc, "grid")
        print(f"\n## scale {sc}: {len(A)} candidate files, {len(G)} grid files, complete {all(x['complete'] for x in A + G)}")
        if A:
            CP = {r["key"]: r for x in A for r in x["results"]}
            tuned = {k: r for k, r in CP.items() if any(s.get("run") == "2026-12-16-a" for s in r["searches"])}
            rel = [k for k in tuned if re.search(r"_r[\d.]+_", k)]
            use = rel if sc == "1" else list(tuned)
            u = float(np.mean([CP[k]["utility"] for k in use]))
            print(f"tuned settings: {len(tuned)} ({len(rel)} face-relative), all U {np.mean([r['utility'] for r in tuned.values()]):.3f}, trained re-ID "
                  f"{np.mean([CP[k]['recognizers']['arcface']['frame']['trained']['acc'] for k in use]):.3f}")
            print(f"PRIMARY 1 ({sc}): U {u:.3f} over {len(use)} ->", "settings tuned on photos keep faces detectable on full video frames" if u >= 0.5 else "they do not" if u < 0.2 else "no claim")
            LFW = {r["key"]: r for f in glob.glob(f"{root}/2026-12-17-b/scaled_x{sc}_r*.json") for r in json.load(open(f))["results"]}
            keys = sorted(k for k in CP if k in LFW and k != "clear_a0_p15" and not any(s.get("run") == "random_candidates" for s in CP[k]["searches"]))
            tr = lambda r, f: (r["recognizers"]["arcface"]["frame"] if f else r["recognizers"]["arcface"])["trained"]["acc"]      # noqa: E731
            rho = spearmanr([tr(LFW[k], 0) for k in keys], [tr(CP[k], 1) for k in keys])[0]
            print(f"PRIMARY 2 ({sc}): rho {rho:.3f} over {len(keys)} settings ->", "carries over" if rho >= 0.8 else "does not carry over")
            for k in keys:
                if not CP[k]["searches"]:
                    print(f"   {k:20s} U {CP[k]['utility']:.3f} (LFW {LFW[k]['utility']:.3f}) trained {tr(CP[k], 1):.3f} (LFW {tr(LFW[k], 0):.3f})")
            g20.load = lambda pattern: files(root, "1" if "_x1_" in pattern else "0.3", "candidates")
            if sc == "0.3":
                print("PRIMARY 3, both sizes, by analyze_20b.py:")
                b = io.StringIO()
                with contextlib.redirect_stdout(b):
                    g20.main()
                print("\n".join(line for line in b.getvalue().split("\n") if not line.startswith("sanity vs")))
        if G:
            h, S = g24.per_probe(G)
            who = np.array(h["probe_person"])
            keys = [k for k in S if k not in (g24.CLEAR, "solid_a0_p15")]
            for cap in (0.10, 0.20):
                u, a, ch = g24.summary(g24.split_half(S, keys, who, cap, "arcface", "arcface"))
                print(f"{'PRIMARY 4' if cap == 0.10 else 'reported'} ({sc}) cap {cap:.2f}: U {u:.3f} a {a:.3f} chosen {ch.most_common(3)}" + (" -> " + g24.verdict_secondary(u, a) if cap == 0.10 else ""))
            ok = [(S[k]["det"].mean(), g24.acc(S, k, "arcface"), k) for k in keys]
            print("   most detectable under 10 %, in sample:", [(round(float(u), 3), round(a, 3), k) for u, a, k in sorted(ok, reverse=True) if a <= 0.10][:4])
        wide = lambda p: {r["key"]: max(x["acc"] for v in r["attack"].values() for x in v.values()) for f in glob.glob(p) for x0 in [json.load(open(f))] if x0.get("method") == "context" for r in x0["results"]}   # noqa: E731
        n, o = wide(f"{root}/2026-12-30-d/r30d_x{sc}_r*.json"), wide(f"{root}/2026-12-30-c/r30c_x{sc}_r0.json")
        if "bgonly_q60" in n:
            print(f"PRIMARY 5 ({sc}): background {n['bgonly_q60']:.4f}, hair removed {n.get('blackbox_q60', float('nan')):.4f}, 25 % mask {o['blackbox_q25']:.4f} ->",
                  "at least half of that is already reached from the background alone" if n["bgonly_q60"] >= o["blackbox_q25"] / 2 else "no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
