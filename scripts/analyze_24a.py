"""
analyze_24a.py -- pre-registered analysis for 2026-12-24-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_24a.py results [--run 2026-12-24-a]
Reads committed results only. Question: does the re-ID cap result of 21-b / 23-a (LFW, still photos) carry over to
surveillance video (ChokePoint portal P1E, grey frames, a good still in the gallery)?

Data: chokepoint_grid scores the 21-b strength grid (eval_scaled.strength_grid: 72 face-relative settings, clear, solid mask)
on ChokePoint with ArcFace, FaceNet and SFace. Unit = frame. a = trained-attacker accuracy on anonymized frames (both folds
averaged; detector misses not included, as in 21-b), U = re-detection rate (YuNet finds the anonymized face again, IoU >= 0.5).
Union attacker: a frame counts as identified in a fold if any of the three trained attackers identifies it.

PRIMARY (29 px, ArcFace trained, frames): the setting chosen on LFW in 21-b at 29 px under cap 0.10 (pixelate_r7_p8, fixed
  before this run), applied to all ChokePoint frames:
  a <= 0.12 and U >= 0.50 -> "the LFW-chosen cap setting carries over to surveillance video at 29 px";
  a > 0.20 -> "the LFW-chosen cap setting does not carry over to surveillance video at 29 px"; otherwise no claim.
SECONDARY (per size, cap 0.10, ArcFace trained, frames): 200 random halves of the portal people (seed 0); on half A take the
  most useful setting with a <= cap; report U and a on half B (no feasible setting -> U = 0):
  U >= 0.50 and a <= 0.12 -> "on video a useful blur or pixelation setting under the cap exists at this size";
  U < 0.20 -> "on video no blur or pixelation setting under the cap keeps faces detectable at this size"; otherwise no claim.
Reported whatever they show: the primary setting at native size, per attacker and for the union, at track level; the
secondary with the union attacker and with caps 0.05 and 0.20; how often each setting is chosen.
Sanity: clear re-detection near 1; the ArcFace frame trained accuracy of settings shared with 20-b agrees within 0.005 when
20-b's files are present (none of the grid settings need be shared; then the check is skipped).
"""

import glob
import json
import sys
from collections import Counter

import numpy as np

SPLITS, SEED = 200, 0
PRIMARY_KEY = "pixelate_r7_p8"
CLEAR = "clear_a0_p15"
REC = ("arcface", "facenet", "sface")


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def load(pattern):
    files = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    return files


def per_probe(files):
    """(head, {key: {"det": (n,), rec: (2, n) bool per fold, rec+"_track": (2, n_t)}}). Union added as "union"."""
    h = files[0]
    n, n_t = h["n_probes"], h["n_tracks"]
    out = {}
    for x in files:
        for r in x["results"]:
            if r["key"] in out:
                continue
            d = {"det": unpack(r["det"], n).astype(float)}
            for name, v in r["recognizers"].items():
                d[name] = np.array([unpack(s, n) for s in v["frame"]["trained"]["hits"]])
                d[name + "_track"] = np.array([unpack(s, n_t) for s in v["track"]["trained"]["hits"]])
            present = [k for k in REC if k in d]
            d["union"] = np.any([d[k] for k in present], 0)
            d["union_track"] = np.any([d[k + "_track"] for k in present], 0)
            out[r["key"]] = d
    return h, out


def acc(S, key, attacker, mask=None):
    x = S[key][attacker]
    return float(x.mean() if mask is None else x[:, mask].mean())


def split_half(S, keys, who, cap, choose_by, score_by, splits=SPLITS, seed=SEED):
    """[(U_B, a_B, chosen key or None)] over random halves of the people in `who` (probe -> person)."""
    people = np.unique(who)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(splits):
        a = rng.permutation(people)[: len(people) // 2]
        mA, mB = np.isin(who, a), ~np.isin(who, a)
        ok = [k for k in keys if acc(S, k, choose_by, mA) <= cap]
        if not ok:
            rows.append((0.0, np.nan, None))
            continue
        best = max(ok, key=lambda k: S[k]["det"][mA].mean())
        rows.append((float(S[best]["det"][mB].mean()), acc(S, best, score_by, mB), best))
    return rows


def summary(rows):
    u = float(np.mean([r[0] for r in rows]))
    a = [r[1] for r in rows if r[2] is not None]
    return u, (float(np.mean(a)) if a else np.nan), Counter(r[2] for r in rows)


def verdict_primary(u, a):
    if a <= 0.12 and u >= 0.50:
        return "the LFW-chosen cap setting carries over to surveillance video at 29 px"
    if a > 0.20:
        return "the LFW-chosen cap setting does not carry over to surveillance video at 29 px"
    return "no qualitative claim"


def verdict_secondary(u, a):
    if u >= 0.50 and a <= 0.12:
        return "on video a useful blur or pixelation setting under the cap exists at this size"
    if u < 0.20:
        return "on video no blur or pixelation setting under the cap keeps faces detectable at this size"
    return "no qualitative claim"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    D = (args[0] if args else "results").rstrip("/")
    run = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else "2026-12-24-a"
    print(f"# analyze_24a.py on {D}/{run}")
    for lab, sc in (("native", "1"), ("29 px", "0.3")):
        h, S = per_probe(load(f"{D}/{run}/chokepoint_grid_x{sc}_r*.json"))
        who = np.array(h["probe_person"])
        keys = [k for k in S if k != CLEAR]
        present = [r for r in REC if r in S[CLEAR]]
        print(f"\n## {lab} ({h['median_face_px']:.0f} px): {len(keys)} settings, {h['n_people']} people, {h['n_probes']} frames, "
              f"{h['n_tracks']} tracks, attackers {present}, missing {h.get('missing_recognizers')}")
        print(f"sanity: clear re-detection {S[CLEAR]['det'].mean():.3f}; clear trained accuracy " +
              ", ".join(f"{r} {acc(S, CLEAR, r):.3f}" for r in present + ['union']))
        if PRIMARY_KEY in S:
            p = S[PRIMARY_KEY]
            line = ", ".join(f"{r} {acc(S, PRIMARY_KEY, r):.3f} (tracks {p[r + '_track'].mean():.3f})" for r in present + ["union"])
            u, a = p["det"].mean(), acc(S, PRIMARY_KEY, "arcface")
            print(f"{PRIMARY_KEY}: U {u:.3f}; trained re-ID {line}")
            if sc == "0.3":
                print(f"PRIMARY: U {u:.3f}, ArcFace a {a:.3f} -> {verdict_primary(u, a)}")
        for cap in (0.10, 0.05, 0.20):
            for by in ("arcface", "union"):
                u, a, ch = summary(split_half(S, keys, who, cap, by, by))
                tag = "SECONDARY" if (cap == 0.10 and by == "arcface") else "reported"
                v = f" -> {verdict_secondary(u, a)}" if tag == "SECONDARY" else ""
                print(f"{tag} cap {cap:.2f} by {by}: half-B U {u:.3f}, a {a:.3f}; chosen "
                      + ", ".join(f"{k} {c}" for k, c in ch.most_common(3)) + v)
        old = sorted(glob.glob(f"{D}/2026-12-20-b/chokepoint_split_x{sc}_r*.json"))
        if old:
            ref = {r["key"]: r["recognizers"]["arcface"]["frame"]["trained"]["acc"] for f in old for r in json.load(open(f))["results"]}
            d = [abs(ref[k] - acc(S, k, "arcface")) for k in S if k in ref]
            print(f"sanity vs 20-b: {len(d)} shared settings" + (f", max |difference| {max(d):.4f}" if d else ""))


if __name__ == "__main__":
    main()
