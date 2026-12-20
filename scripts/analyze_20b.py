"""
analyze_20b.py -- pre-registered analysis for 2026-12-20-b (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_20b.py results [--run 2026-12-20-b]
Reads committed results only. Review M1: does tuning on footage of the deployment camera transfer to unseen people on that
camera, and does it beat the settings tuned on LFW?

Candidates: every setting scored by chokepoint_split (audit grid, best configurations of 2026-12-16-a and 2026-12-18-a,
and 60 random anonymization settings drawn with search_space.sample, seed 2020). ArcFace, frames, trained attacker.
Score of a setting on a set of ChokePoint people (the paper's objective, with every probe detected, i.e. recall 1):
    P = 1 - (e - chance) / (clear - chance),  e = trained-attacker accuracy on their anonymized frames,
    clear = the same on clear frames, chance = 1 / (portal people + half the LFW distractors);  U = re-detection rate
    (anonymized face found again by YuNet at IoU >= 0.5);  score = P * U.
Split-half: 200 random splits of the portal people into halves (seed 0). On half A pick the best candidate ("CP-tuned");
report its score on half B. "LFW-tuned" = the mean half-B score over the best configurations of the LFW searches
(2026-12-16-a and 2026-12-18-a, each search counted once). "Default" = gaussian_r70_p15 (seeded TPE's first default).
PRIMARY, per size: CP-tuned half-B score above the LFW-tuned half-B score in >= 95 % of splits AND by >= 0.10 on average
  -> "tuning on the camera's own footage transfers to unseen people on that camera and beats tuning on LFW";
  CP-tuned above LFW-tuned in < 50 % of splits -> "camera-specific tuning does not help"; otherwise reported without a claim.
Reported whatever they show: the same against the default; half-B trained re-ID and re-detection of the CP-tuned choice;
how often each candidate is chosen; optimism (half-A minus half-B score of the choice); track-level re-ID of the choice.
Sanity: the clear row has re-detection 1.0 and the 17-c values of every setting shared with 17-c agree within 0.005
(ArcFace frame trained accuracy), when 17-c's files are present.
"""

import glob
import json
import sys
from collections import Counter

import numpy as np

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
D = (ARGS[0] if ARGS else "results").rstrip("/")
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else "2026-12-20-b"
SPLITS, SEED = 200, 0
DEFAULT = "gaussian_r70_p15"


def unpack(s, n):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def load(pattern):
    files = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    assert files and all(x["complete"] for x in files), pattern
    return files


def per_probe(files):
    """(head, {key: dict(det, tr, tr_track, searches)}) with per-probe arrays."""
    h = files[0]
    n, n_t = h["n_probes"], h["n_tracks"]
    out = {}
    for x in files:
        for r in x["results"]:
            if r["key"] in out and r["key"] != "clear_a0_p15":
                continue
            a = r["recognizers"]["arcface"]
            tr = np.mean([unpack(s, n) for s in a["frame"]["trained"]["hits"]], 0)
            tt = np.mean([unpack(s, n_t) for s in a["track"]["trained"]["hits"]], 0)
            out[r["key"]] = {"det": unpack(r["det"], n).astype(float), "tr": tr, "tr_track": tt,
                             "searches": r.get("searches", [])}
    return h, out


def main():
    print(f"# analyze_20b.py on {D}/{RUN}")
    for lab, sc in (("native (66 px)", "1"), ("29 px", "0.3")):
        files = load(f"{D}/{RUN}/chokepoint_split_x{sc}_r*.json")
        h, S = per_probe(files)
        who = np.array(h["probe_person"])
        track_person = np.zeros(h["n_tracks"], int)
        track_person[np.array(h["probe_track"])] = who
        people = np.unique(who)
        chance = 1.0 / (h["n_people"] + h["n_distractors"] / 2)
        clear = S["clear_a0_p15"]
        keys = [k for k in S if k != "clear_a0_p15"]
        lfw = [k for k in keys for s in S[k]["searches"] if s.get("run") in ("2026-12-16-a", "2026-12-18-a")]
        print(f"\n## {lab}: {len(keys)} candidates ({sum(1 for k in keys if any(s.get('run') == 'random_candidates' for s in S[k]['searches']))} random), "
              f"{len(people)} people, {h['n_probes']} probes, LFW-tuned searches {len(lfw)} ({len(set(lfw))} distinct settings), chance {chance:.4f}")
        print(f"sanity: clear re-detection {clear['det'].mean():.3f}, clear trained re-ID {clear['tr'].mean():.3f}")

        def score(k, mask):
            c = clear["tr"][mask].mean()
            e = S[k]["tr"][mask].mean()
            p = min(1.0, max(0.0, 1 - (e - chance) / max(c - chance, 1e-6)))
            return p * S[k]["det"][mask].mean()

        rng = np.random.default_rng(SEED)
        rows, chosen = [], Counter()
        for _ in range(SPLITS):
            a = rng.permutation(people)[: len(people) // 2]
            mA, mB = np.isin(who, a), ~np.isin(who, a)
            tB = ~np.isin(track_person, a)
            best = max(keys, key=lambda k: score(k, mA))
            chosen[best] += 1
            rows.append({"cpA": score(best, mA), "cpB": score(best, mB), "lfwB": float(np.mean([score(k, mB) for k in lfw])),
                         "defB": score(DEFAULT, mB) if DEFAULT in S else np.nan, "reidB": S[best]["tr"][mB].mean(),
                         "detB": S[best]["det"][mB].mean(), "trackB": S[best]["tr_track"][tB].mean()})
        R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        win = (R["cpB"] > R["lfwB"]).mean()
        gap = (R["cpB"] - R["lfwB"]).mean()
        verdict = ("transfers and beats LFW tuning" if win >= 0.95 and gap >= 0.10 else
                   "camera-specific tuning does not help" if win < 0.50 else "no qualitative claim")
        print(f"CP-tuned half-B {R['cpB'].mean():.3f} (half-A {R['cpA'].mean():.3f}, optimism {(R['cpA'] - R['cpB']).mean():.3f}) | "
              f"LFW-tuned half-B {R['lfwB'].mean():.3f} | default {DEFAULT} half-B {np.nanmean(R['defB']):.3f}")
        print(f"PRIMARY: CP-tuned > LFW-tuned in {100 * win:.1f}% of splits, mean gap {gap:+.3f} -> {verdict}")
        print(f"vs default: CP-tuned > default in {100 * (R['cpB'] > R['defB']).mean():.1f}% of splits, mean gap {np.nanmean(R['cpB'] - R['defB']):+.3f}")
        print(f"CP-tuned choice on half B: trained re-ID frames {100 * R['reidB'].mean():.1f}% (tracks {100 * R['trackB'].mean():.1f}%), "
              f"re-detection {100 * R['detB'].mean():.1f}%")
        print("chosen most often: " + ", ".join(f"{k} {v}" for k, v in chosen.most_common(5)))
        allp = np.ones(len(who), bool)
        top = sorted(keys, key=lambda k: -score(k, allp))[:5]
        print("best on all people (in-sample): " + ", ".join(
            f"{k} {score(k, allp):.3f} (re-ID {100 * S[k]['tr'].mean():.1f}%, det {100 * S[k]['det'].mean():.1f}%)" for k in top))
        old = sorted(glob.glob(f"{D}/2026-12-17-c/chokepoint_x{sc}_r*.json"))
        if old:
            ref = {r["key"]: r["recognizers"]["arcface"]["frame"]["trained"]["acc"] for f in old for r in json.load(open(f))["results"]}
            d = [abs(ref[k] - S[k]["tr"].mean()) for k in S if k in ref]
            print(f"sanity vs 17-c: {len(d)} shared settings, max |difference| in trained re-ID {max(d):.4f}")


if __name__ == "__main__":
    main()
