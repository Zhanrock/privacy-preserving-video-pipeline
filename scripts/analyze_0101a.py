"""
analyze_0101a.py -- pre-registered analysis for 2027-01-01-a (see experiments/LOG.md), written before the run
============================================================================================================
    python scripts/analyze_0101a.py results
ChokePoint's second portal P2E: other cameras, other light, 29 people, recorded a month after portal 1 (data set page). All per size (80 / 29 px classes).
PRIMARY 1 (same day, second portal): OSNet-AIN under the average head, gallery = clear tracks of the other P2E sequences. >= 0.50 -> "does not hide the person there
  either"; < 0.20 -> "hides the person"; else no claim.
PRIMARY 2 (a month apart): the same probes, gallery = the clear P1E tracks of the people seen at both portals. Unmasked probes must reach 0.50, otherwise "ceiling too low, no
  claim". Then under the average head <= 0.20 -> "a month later the network no longer names them"; >= 0.50 -> "it names them a month later too"; else no claim.
PRIMARY 3 (average head on P2E): YuNet U >= 0.50 and the strongest attack on the aligned face (plain, matched, head, before and after restoration) <= 0.10 -> "useful under the
  cap on the second portal"; U < 0.50 or > 0.12 -> "not useful"; else no claim.
PRIMARY 4 (29 px only): the blur of 110 % (padding 8) and 5 blocks (padding 8), which stayed under the cap on P1E. Both U >= 0.50 and strongest attack <= 0.10 -> "the small-face
  settings carry over to the second portal"; either U < 0.50 or > 0.12 -> "they do not"; else no claim.
PRIMARY 5 (average head on P2E, YuNet and RetinaFace): the rule of primary 3 of 30-i -> "face tracking keeps working".
PRIMARY 6 (photos): ArcFace fine-tuned on DeepPrivacy2 with a margin of 25 % (best of its galleries) <= 0.10 -> "stays under the cap"; > 0.12 -> "over the cap"; else no claim.
Reported whatever they show, HERE AND IN THE PAPER: every OSNet-AIN row at P2E and across portals, the 70 % blur on P2E, all detectors, the wide view, DeepPrivacy2 without a margin.
"""
import glob
import json
import sys

from analyze_30i import summary, verdict


def face(r):
    """Strongest attack on the aligned face, over frames."""
    return max(x["acc"] for m in ("aligned", "restored") if m in r["attack"] for x in r["attack"][m]["frame"].values())


def claim(u, a, yes, no):
    return yes if u >= 0.5 and a <= 0.10 else no if u < 0.5 or a > 0.12 else "no claim"


def main(root="results"):
    import numpy as np
    for sc in ("1", "0.3"):
        J = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/2027-01-01-a/r0101a_x{sc}_r*.json"))]
        print(f"\n## scale {sc}: {len(J)} files")
        ff, tr = {}, {}
        for x in J:
            if x["method"] == "person_reid":
                print({k: v for k, v in x["video_info"].items() if not isinstance(v, list)}, {k: v for k, v in x["gallery_info"].items() if not isinstance(v, list)})
                V = {r["key"]: r["attack"] for r in x["video"]}
                for k, a in V.items():
                    print("  ", k, {m: {g: round(y["acc"], 3) for g, y in z.items()} for m, z in a.items()}, "people at both", a["osnet_ain"]["other_clear"]["people"])
                if "avghead_q25" in V:
                    a, c = V["avghead_q25"]["osnet_ain"], V["clear"]["osnet_ain"]["other_clear"]["acc"]
                    s, o = a["clear"]["acc"], a["other_clear"]["acc"]
                    print(f"PRIMARY 1 ({sc}): {s:.3f} ->", "does not hide the person there either" if s >= 0.5 else "hides the person" if s < 0.2 else "no claim")
                    print(f"PRIMARY 2 ({sc}): unmasked {c:.3f}, average head {o:.3f} ->", "ceiling too low, no claim" if c < 0.5 else "a month later the network no longer names them" if o <= 0.2
                          else "it names them a month later too" if o >= 0.5 else "no claim")
            elif x["method"] == "fullframe":
                print({k: x[k] for k in ("portal_name", "n_probes", "n_wanted", "n_lost", "n_people", "n_tracks", "median_face_px", "complete")})
                for r in x["results"]:
                    ff[r["key"]] = r
                    n = x["n_probes"]
                    o = {d: round(float(np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:n].mean()), 3) for d, h in r["other_detectors"].items()}
                    print("  ", r["key"], f"U {r['utility']:.3f}", o, f"face {face(r):.4f}", {m: {u: {a: round(y["acc"], 3) for a, y in w.items()} for u, w in v.items()} for m, v in r["attack"].items()})
            elif x["method"] == "tracking":
                tr[x["key"]] = x
                print("  track", x["key"], len(x["sequences"]), "sequences", x["complete"], {c: [round(v, 3) for v in summary(x, c)] for c in ("yunet", "retinaface", "person")})
            elif x["method"] == "finetuned_arcface":
                a = max(v["acc"] for v in x["finetuned"].values())
                print("  fine-tuned", x["setting"], x["spec"], f"U {x['utility']:.3f}", {k: round(v["acc"], 4) for k, v in x["finetuned"].items()}, "frozen", {k: round(v["acc"], 4) for k, v in x["frozen_arcface"].items()}, x["complete"])
                if x["spec"]["strength"] == 25:
                    print(f"PRIMARY 6 ({sc}): {a:.4f} ->", "stays under the cap" if a <= 0.10 else "over the cap" if a > 0.12 else "no claim")
        if "avghead_q25" in ff:
            r = ff["avghead_q25"]
            print(f"PRIMARY 3 ({sc}): U {r['utility']:.3f} face {face(r):.4f} ->", claim(r["utility"], face(r), "useful under the cap on the second portal", "not useful"))
        S = [ff[k] for k in ("gaussian_r110_p8", "pixelate_r5_p8") if k in ff]
        if sc == "0.3" and len(S) == 2:
            print("PRIMARY 4:", [(round(r["utility"], 3), round(face(r), 4)) for r in S], "->", claim(min(r["utility"] for r in S), max(face(r) for r in S), "the small-face settings carry over to the second portal", "they do not"))
        if {"clear", "avghead_q25"} <= set(tr):
            v = {c: verdict(summary(tr["avghead_q25"], c), summary(tr["clear"], c), "face tracking keeps working", "it does not") for c in ("yunet", "retinaface")}
            print(f"PRIMARY 5 ({sc}):", v)


if __name__ == "__main__":
    main(*sys.argv[1:])
