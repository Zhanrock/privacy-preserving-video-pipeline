"""
analyze_30f.py -- pre-registered analysis for 2026-12-30-f (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30f.py results
Detectors: YuNet (0.45, as everywhere), RetinaFace (InsightFace det_10g, 0.5) and Haar cascades; a face counts if a box reaches IoU 0.5.
a(setting) = the strongest of plain and linear head (21-b), and plain and head after restoration (29-d, -e, -f, 30-a, and for the settings first
restored here with the crop aligned on the box). Every one of the 72 settings that the linear head leaves at 10 % or less is restored.
PRIMARY 1 (per size and detector): no setting with U >= 0.50 has a <= 0.12 -> "no setting of the grid is useful under the cap for this detector"; one with a <= 0.10 ->
  "at least one is"; else no claim.
PRIMARY 2 (per size, full video frames): avghead_q25 detected in >= 0.90 of the frames by all three -> "the drawn head is accepted by all three detectors on video"; else no claim.
PRIMARY 3 (29 px, full video frames; gaussian_r110_p8, gaussian_r120_p8, pixelate_r5_p8, which survived 30-e): U >= 0.50 for all three detectors in each -> "they keep faces
  detectable for all three detectors"; none of the three settings does -> "for none"; else no claim.
PRIMARY 4 (the same three): fine-tuned ArcFace (ft_both, frames) <= 0.10 in all -> "they also hold against the fine-tuned ArcFace"; > 0.12 in one -> "at least one does not"; else no claim.
Reported whatever they show: all rates per detector, the galleries of portal people alone.
"""
import glob
import json
import sys

import numpy as np

from analyze_29d import best

DET = ("yunet", "retinaface", "haar_cascade")


def frac(h, n):
    return float(np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:n].mean())


def main(root="results"):
    for sc in ("1", "0.3"):
        F = [json.load(open(f)) for f in glob.glob(f"{root}/2026-12-30-f/r30f_x{sc}_r*.json") + glob.glob(f"{root}/2026-12-30-g/r30g_x{sc}_r*.json")]    # -g: six settings cut off in -f
        G = {r["key"]: best(r["recognizers"]["arcface"]) for f in glob.glob(f"{root}/2026-12-21-b/scaled_grid_x{sc}_r*.json") for r in json.load(open(f))["results"]}
        G = {k: v for k, v in G.items() if k[:4] in ("gaus", "pixe")}
        R = {}
        for f in sorted(glob.glob(f"{root}/2026-12-29-[def]/restorer*_x{sc}_r*.json") + glob.glob(f"{root}/2026-12-30-[abf]/r30*_x{sc}_r*.json")):
            x = json.load(open(f))
            if "restored" in x and x["setting"] in G and (x.get("job", x["setting"]) == x["setting"] or x["job"] == x["setting"] + "@box"):
                R[x["setting"]] = max(R.get(x["setting"], 0), best(x["restored"]), best(x["unrestored"]))
        U = {r["key"]: {"yunet": r["utility"], **r["other_detectors"]} for x in F if x.get("method") == "scaled" for r in x["results"] if r["key"] in G}
        a = {k: max(G[k], R.get(k, 0)) for k in G}
        miss = [k for k in G if G[k] <= 0.10 and k not in R]
        print(f"\n## scale {sc}: {len(F)} files, {len(U)} settings with three detectors, {len(R)} restored, still to restore: {miss}")
        for d in DET if len(U) == len(G) else ():
            c = sorted((a[k], k, U[k][d]) for k in G if U[k][d] >= 0.50)
            print(f"PRIMARY 1 ({sc}, {d}): {len(c)} settings with U >= 0.5, lowest {[(round(x, 3), k, round(u, 2)) for x, k, u in c[:3]]} ->",
                  "no claim (settings missing)" if miss else "at least one is" if c and c[0][0] <= 0.10 else "no setting of the grid is useful under the cap for this detector" if not c or c[0][0] > 0.12 else "no claim")
        for k in ("gaussian_r50_p8", "gaussian_r70_p15", "gaussian_r85_p0", "pixelate_r12_p0", "pixelate_r10_p0", "pixelate_r7_p8", "pixelate_r6_p8"):
            if k in U:
                print(f"   {k:18s}", {d: round(U[k][d], 3) for d in DET}, f"a {a[k]:.3f}")
        low = [k for k in G if a[k] <= 0.10]
        print("   settings with a <= 0.10:", [(k, round(a[k], 3), {d: round(U[k][d], 2) for d in DET} if k in U else None) for k in low])
        V = {r["key"]: (r, x["n_probes"]) for x in F if x.get("method") == "fullframe" for r in x["results"]}
        for k, (r, n) in V.items():
            u = {"yunet": r["utility"], **{d: frac(h, n) for d, h in r.get("other_detectors", {}).items()}}
            print(f"   video {k:18s}", {d: round(v, 3) for d, v in u.items()}, "portal", {m: {q: round(v, 3) for q, v in w.items()} for m, w in r.get("portal", {}).items()},
                  "fine-tuned", {q: round(w["ft_both"]["acc"], 4) for q, w in r["attack"].get("finetuned", {}).items()})
            if k == "avghead_q25":
                print(f"PRIMARY 2 ({sc}): ->", "the drawn head is accepted by all three detectors on video" if min(u.values()) >= 0.90 else "no claim")
        S = [k for k in ("gaussian_r110_p8", "gaussian_r120_p8", "pixelate_r5_p8") if k in V]
        if sc == "0.3" and len(S) == 3:
            m = [min([V[k][0]["utility"]] + [frac(h, V[k][1]) for h in V[k][0]["other_detectors"].values()]) for k in S]
            print("PRIMARY 3:", np.round(m, 3), "->", "they keep faces detectable for all three detectors" if min(m) >= 0.5 else "for none" if max(m) < 0.5 else "no claim")
            t = [V[k][0]["attack"]["finetuned"]["frame"]["ft_both"]["acc"] for k in S]
            print("PRIMARY 4:", np.round(t, 4), "->", "they also hold against the fine-tuned ArcFace" if max(t) <= 0.10 else "at least one does not" if max(t) > 0.12 else "no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
