"""
analyze_23a.py -- pre-registered analysis for 2026-12-23-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_23a.py results
Does the 21-b result hold for attackers other than ArcFace? 23-a scores the same strength grid (eval_scaled.py --grid,
all 1,680 LFW people, both sizes) with the trained attacker on FaceNet and SFace embeddings; 21-b has ArcFace.
  a_X = trained-attacker accuracy with recognizer X on anonymized faces (detector misses not included), U = re-detection.
Split-half as in 21-b: 200 random halves of the people (seed 0), choose on half A, score on half B; infeasible -> U = 0.
PRIMARY (29 px, cap 0.10, FaceNet as the attacker; means over splits on half B):
  U >= 0.50 and a_facenet <= 0.12 -> "the 29 px result holds against a second attacker (FaceNet)";
  U < 0.20 -> "against FaceNet no setting under the cap keeps faces detectable at 29 px"; otherwise no qualitative claim.
REGISTERED SECONDARY (29 px, cap 0.10): the setting chosen on half A against ArcFace (a_arcface <= 0.10), its a_facenet on half B:
  <= 0.12 -> "a setting tuned against ArcFace stays under the cap against FaceNet"; > 0.20 -> "the ArcFace-tuned
  setting does not hold against FaceNet"; otherwise no qualitative claim.
Reported whatever they show: 96 px; SFace in place of FaceNet; the union attacker (a person counts as identified if any of
the three succeeds, per fold); caps 0.05 and 0.20; per-attacker clear accuracy.
Sanity: re-detection in 23-a equals 21-b for every setting (same detector and photos) within 0.002; same people count.
"""
import glob
import json
import sys
from collections import Counter

import numpy as np

SPLITS, SEED, CAP = 200, 0, 0.10


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def load(pattern, recognizers):
    """{key: {"method", "det" (n,), recognizer: (folds, n) bool hits}}; recognizers missing from a file are skipped."""
    files = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    n = files[0]["n_people"]
    out = {}
    for x in files:
        for r in x["results"]:
            d = {"method": r["spec"]["method"], "det": np.mean([unpack(s, n) for s in r["found"]], 0)}
            for name in recognizers:
                if name in r["recognizers"]:
                    d[name] = np.array([unpack(s, n) for s in r["recognizers"][name]["trained"]["hits"]])
            out[r["key"]] = d
    assert len(out) == files[0]["n_settings_total"], (len(out), files[0]["n_settings_total"])
    return n, out


def acc(S, key, attacker):
    """Per-person accuracy (mean over folds); attacker is a recognizer name or a tuple (union of those)."""
    if isinstance(attacker, tuple):
        return np.logical_or.reduce([S[key][a] for a in attacker]).mean(0)
    return S[key][attacker].mean(0)


def split_half(S, keys, n, cap, choose_by, score_by):
    """Rows (U on half B, score_by accuracy on half B, key); the setting is chosen on half A by choose_by <= cap."""
    rng = np.random.default_rng(SEED)
    Ach = np.array([acc(S, k, choose_by) for k in keys])
    Asc = np.array([acc(S, k, score_by) for k in keys])
    U = np.array([S[k]["det"] for k in keys])
    rows = []
    for _ in range(SPLITS):
        half = np.zeros(n, bool)
        half[rng.permutation(n)[: n // 2]] = True
        ok = Ach[:, half].mean(1) <= cap
        if not ok.any():
            rows.append((0.0, np.nan, None))
            continue
        i = int(np.argmax(np.where(ok, U[:, half].mean(1), -1)))
        rows.append((U[i, ~half].mean(), Asc[i, ~half].mean(), keys[i]))
    return rows


def summary(rows):
    u = float(np.mean([r[0] for r in rows]))
    ok = [r[1] for r in rows if r[2]]
    a = float(np.mean(ok)) if ok else float("nan")
    return u, a, f"feasible {len(ok)}/{len(rows)}, half-B U {u:.3f}, half-B a {a:.3f}, chosen " + \
        ", ".join(f"{k} {v}" for k, v in Counter(r[2] for r in rows if r[2]).most_common(3))


def verdict_primary(u, a):
    if u >= 0.50 and a <= 0.12:
        return "the 29 px result holds against a second attacker (FaceNet)"
    return "against FaceNet no setting under the cap keeps faces detectable at 29 px" if u < 0.20 else "no qualitative claim"


def verdict_transfer(a):
    if a <= 0.12:
        return "a setting tuned against ArcFace stays under the cap against FaceNet"
    return "the ArcFace-tuned setting does not hold against FaceNet" if a > 0.20 else "no qualitative claim"


def merge(base, other):
    for k, v in other.items():
        assert k in base, k
        assert abs(base[k]["det"].mean() - v["det"].mean()) <= 0.002, (k, base[k]["det"].mean(), v["det"].mean())
        base[k].update({r: x for r, x in v.items() if r not in ("method", "det")})
    return base


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = (args[0] if args else "results").rstrip("/")
    for lab, sc in (("96 px", "1"), ("29 px", "0.3")):
        n0, S = load(f"{d}/2026-12-21-b/scaled_grid_x{sc}_r*.json", ["arcface"])
        n1, T = load(f"{d}/2026-12-23-a/scaled_grid_xattk_x{sc}_r*.json", ["facenet", "sface"])
        assert n0 == n1, (n0, n1)
        S = merge(S, T)
        n = n0
        recs = [r for r in ("arcface", "facenet", "sface") if all(r in v for v in S.values())]
        keys = [k for k in S if S[k]["method"] in ("gaussian", "pixelate")]
        print(f"\n## {lab}: {n} people, {len(keys)} candidates, attackers {recs}; re-detection equal to 21-b within 0.002")
        print("clear accuracy: " + ", ".join(f"{r} {acc(S, 'clear_a0_p15', r).mean():.3f}" for r in recs))
        attackers = recs[1:] + ([tuple(recs)] if len(recs) > 1 else [])
        for cap in (0.05, 0.10, 0.20):
            for att in attackers:
                name = "+".join(att) if isinstance(att, tuple) else att
                u, a, text = summary(split_half(S, keys, n, cap, att, att))
                tag = "PRIMARY " if (sc == "0.3" and cap == CAP and att == "facenet") else ""
                print(f"{tag}chosen and scored by {name}, cap {cap:.2f}: {text}" + (f" -> {verdict_primary(u, a)}" if tag else ""))
                u, a, text = summary(split_half(S, keys, n, cap, "arcface", att))
                tag = "SECONDARY " if (sc == "0.3" and cap == CAP and att == "facenet") else ""
                print(f"{tag}chosen by arcface, scored by {name}, cap {cap:.2f}: {text}" + (f" -> {verdict_transfer(a)}" if tag else ""))
        print("all settings (a per attacker, U): " + "; ".join(
            f"{k} " + " ".join(f"{acc(S, k, r).mean():.3f}" for r in recs) + f" {S[k]['det'].mean():.3f}" for k in keys))


if __name__ == "__main__":
    main()
