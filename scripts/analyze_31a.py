"""
analyze_31a.py -- pre-registered analysis for 2026-12-31-a (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_31a.py results
PRIMARY 1 (video, per size): OSNet-AIN, average head on the probe, clear tracks of the other sequences as gallery, 25 people, share of tracks named:
  >= 0.50 -> "the average head does not hide who a person is from a person re-identification network"; < 0.20 -> "it does"; else no claim.
PRIMARY 2 (same, per size): average head and black mask of the same size within 0.05 of each other -> "the drawn head does not matter to it"; apart by more
  than 0.10 -> "it matters"; else no claim.
PRIMARY 3 (photos, per size, 70 % blur): GFPGAN, best of plain and head on restored crops, against the best of the same for our restorer (run 30-a, aligned
  crop): lower by 0.05 or more -> "the published restorer is the weaker attack"; higher by 0.05 or more -> "our restorer understates the risk"; else "no difference".
  If only the one-way rate is complete, both sides use plain matching, second photos as probes.
PRIMARY 4 (photos, per size): DeepPrivacy2 "useful under the cap": U >= 0.50 (YuNet) and strongest face attack (plain, matched, head, all before and after our
  restorer) <= 0.10; U < 0.50 or attack > 0.12 -> "not useful"; else no claim.
PRIMARY 5 (video, per size): DeepPrivacy2, face tracks for YuNet and RetinaFace each: the rule of analyze_30i.py, primary 3, against its clear rows.
Reported whatever they show, HERE AND IN THE PAPER: every OSNet row on video (frames of the same day, "far" = other camera too) and on photos, the clear rates of all
  networks, GFPGAN on the other three settings, the wide view and the person tracks under DeepPrivacy2, its rates per detector.
"""
import glob
import json
import sys

import numpy as np

from analyze_30i import summary, verdict
from eval_scaled import unpack


def boot(x, person, key, r=2000):
    """95 % interval over people."""
    h, ok = unpack(x["hits"], len(person)), unpack(x["usable"], len(person))
    P = np.unique(person)
    s, c = np.array([(h & ok)[person == p].sum() for p in P]), np.array([ok[person == p].sum() for p in P])
    i = np.random.default_rng(0).integers(0, len(P), (r, len(P)))
    return np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5]).round(3).tolist()


def strongest(s):
    return max(s[k]["acc"] for k in ("raw_clear_half", "raw_matched", "trained"))


def plain_head(s):
    return max(s[k]["acc"] for k in ("raw_clear_half", "trained"))


def ours(root, sc):
    out = []
    for f in glob.glob(f"{root}/2026-1[23]-*/r*_x{sc}_r*.json"):
        x = json.load(open(f))
        if x.get("method") == "restorer" and x.get("job") == "gaussian_r70_p15@box" and x.get("complete"):
            out.append(x)
    assert out, "no aligned run of our restorer"
    return out[0]


def main(root="results"):
    for sc in ("1", "0.3"):
        J = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/2026-12-31-[abdefg]/r31[abdefg]_x{sc}_r*.json"))]
        print(f"\n## scale {sc}: {len(J)} files")
        V = {}
        for x in J:
            if x.get("method") != "person_reid":
                continue
            person = np.array(x["video_info"]["person"])
            for r in x["video"]:
                V.setdefault(r["key"], r["attack"]["osnet_ain"]["clear"]["acc"])
                for m, v in r["attack"].items():
                    print(f"  video {r['key']:18s} {m:10s}", {g: (round(y["acc"], 3), boot(y, person, g)) for g, y in v.items()})
            for r in x["photos"]:
                print(f"  photos {r['key']:18s}", {m: {a: round(y["acc"], 3) for a, y in v.items()} for m, v in r["attack"].items()})
        if {"avghead_q25", "blackbox_q25"} <= set(V):
            a, b = V["avghead_q25"], V["blackbox_q25"]
            print(f"PRIMARY 1 ({sc}): {a:.3f} ->", "does not hide who a person is" if a >= 0.5 else "it does" if a < 0.2 else "no claim")
            print(f"PRIMARY 2 ({sc}): {a:.3f} against {b:.3f} ->", "the drawn head does not matter" if abs(a - b) <= 0.05 else "it matters" if abs(a - b) > 0.10 else "no claim")
        for x in J:
            if x.get("method") == "published_restorer":
                q = {k: {a: round(y["acc"], 4) for a, y in x[k].items()} for k in ("unrestored", "one_way", "restored") if k in x}
                print(f"  GFPGAN {x['setting']}", q, "complete", x["complete"])
                if x["setting"] == "gaussian_r70_p15":
                    o = ours(root, sc)
                    if x["complete"]:
                        a, b = plain_head(x["restored"]), plain_head(o["restored"])
                    else:
                        a, b = x["one_way"]["raw_clear_half"]["acc"], float(unpack(o["restored"]["raw_clear_half"]["hits"][0], o["n_people"]).mean())
                    print(f"PRIMARY 3 ({sc}): {a:.4f} against ours {b:.4f} ->", "the published restorer is the weaker attack" if a <= b - 0.05 else "our restorer understates the risk" if a >= b + 0.05 else "no difference")
            if x.get("method") == "restorer" and x.get("job") == "dp2face@box":
                a = max(strongest(x["unrestored"]), strongest(x["restored"]))
                print("  DeepPrivacy2", {k: {a: round(y["acc"], 4) for a, y in x[k].items()} for k in ("unrestored", "restored")}, "others", x["other_detectors"], "complete", x["complete"])
                print(f"PRIMARY 4 ({sc}): U {x['utility']:.3f} strongest {a:.4f} ->", "useful under the cap" if x["utility"] >= 0.5 and a <= 0.10 else "not useful" if x["utility"] < 0.5 or a > 0.12 else "no claim")
            if x.get("method") == "context":
                for r in x["results"]:
                    print("  wide view", r["key"], {m: {a: round(y["acc"], 3) for a, y in v.items()} for m, v in r["attack"].items()})
        t = [x for x in J if x.get("method") == "tracking"]
        if t:
            x = {"sequences": {k: v for y in t for k, v in y["sequences"].items()}}
            c = json.load(open(f"{root}/2026-12-30-i/r30i_x{sc}_r0.json"))
            for q in ("yunet", "retinaface", "person"):
                a, b = summary(x, q), summary(c, q)
                print(f"  tracks {q}: {np.round(a, 3).tolist()} clear {np.round(b, 3).tolist()} sequences {len(x['sequences'])}")
                if q != "person":
                    print(f"PRIMARY 5 ({sc}, {q}):", verdict(a, b, "face tracking keeps working", "it does not") if len(x["sequences"]) == 12 else "incomplete")


if __name__ == "__main__":
    main(*sys.argv[1:])
