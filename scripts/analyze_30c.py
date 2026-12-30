"""
analyze_30c.py -- pre-registered analysis for 2026-12-30-c (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30c.py results
wide(setting) = the best of ArcFace and ResNet-50 on the views of 2 and 3 face widths and the whole photo, each plain, matched and trained
(eval_context.py), and at 96 px the fine-tuned ArcFace on 2 and 3 widths where it was run. Galleries of half the 1,680 people, chance 0.12 %.
PRIMARY 1 (per size, avghead_q25 on LFW): wide <= 0.10 -> "what surrounds the mask stays under the cap"; > 0.12 -> "what surrounds the mask names
  people above the cap"; else no claim.
PRIMARY 2 (per size): wide(bgonly_q60) >= half of wide(blackbox_q25) -> "at least half of that is already reached from the background alone"; else no claim.
PRIMARY 3 (per size): |wide(avghead_q25) - wide(blackbox_q25)| <= 0.03, without the fine-tuned attacker -> "the drawn head does not change what the
  surroundings give away"; else no claim.
PRIMARY 4 (per size, full ChokePoint frames, avghead_q25): a = the best of all attackers of eval_fullframe.py on single frames. U >= 0.50 and a <= 0.10 ->
  "useful under the cap on full frames"; U < 0.50 or a > 0.12 -> "not useful"; else no claim.
PRIMARY 5 (per size, full frames, gaussian_r70_p15): U >= 0.50 -> "the blur keeps faces detectable once the surroundings are there"; < 0.20 -> "it does not"; else no claim.
Reported whatever they show: every other cell, tracks, the share of real pixels in each view.
"""
import glob
import json
import sys

from analyze_30a import useful


def main(root="results"):
    D = f"{root}/2026-12-30-c"
    for sc in ("1", "0.3"):
        J = {int(f.rsplit("_r", 1)[1][:-5]): json.load(open(f)) for f in glob.glob(f"{D}/r30c_x{sc}_r*.json")}
        print(f"\n## scale {sc}: {len(J)} files")
        T = {(x["setting"], x["view"]): x["finetuned"] for x in J.values() if x.get("method") == "finetuned_arcface" and "finetuned" in x}
        for k, v in T.items():
            print("  fine-tuned", k, {a: round(x["acc"], 4) for a, x in v.items()})
        W = {}
        for r in J.get(0, {}).get("results", []):
            W[r["key"]] = max(x["acc"] for v in r["attack"].values() for x in v.values())
            print(f"  {r['key']:18s} wide {W[r['key']]:.4f} real { {k: round(v, 2) for k, v in r['real'].items()} } "
                  + " ".join(f"{k}:" + "/".join(f"{100 * x['acc']:.1f}" for x in v.values()) for k, v in r["attack"].items()))
        if "avghead_q25" in W:
            full = {k: max([v] + [x["acc"] for (s, _), f in T.items() if s == k for x in f.values()]) for k, v in W.items()}
            a = full["avghead_q25"]
            print(f"PRIMARY 1 ({sc}): {a:.4f} ->", "what surrounds the mask stays under the cap" if a <= 0.10 else "what surrounds the mask names people above the cap" if a > 0.12 else "no claim")
            if "bgonly_q60" not in W:                        # after the run: the job was cut off by the time limit before this control
                print(f"PRIMARY 2 ({sc}): bgonly_q60 missing")
            b, c = W.get("bgonly_q60", 0.0), W["blackbox_q25"]
            if "bgonly_q60" in W:
                print(f"PRIMARY 2 ({sc}): {b:.4f} of {c:.4f} ->", "at least half of that is already reached from the background alone" if b >= c / 2 else "no claim")
            d = W["avghead_q25"] - c
            print(f"PRIMARY 3 ({sc}): {d:+.4f} ->", "the drawn head does not change what the surroundings give away" if abs(d) <= 0.03 else "no claim")
        for i in (1, 2, 3):
            x = J.get(i, {})
            if x:
                print(f"  full frames r{i}: {x['n_probes']} of {x['n_wanted']} probes, {x['n_people']} people, {x['n_tracks']} tracks, {len(x['sessions'])} sequences, {x['median_face_px']:.0f} px, complete {x['complete']}")
            for r in x.get("results", []):
                b = {u: max((y["acc"], f"{m}:{a}") for m, v in r["attack"].items() for a, y in v[u].items()) for u in ("frame", "track")}
                print(f"  {r['key']:18s} U {r['utility']:.3f} fallback {r['fallback']:.3f} best frame {b['frame'][0]:.3f} {b['frame'][1]} track {b['track'][0]:.3f} {b['track'][1]} | "
                      + " ".join(f"{m} {max(y['acc'] for y in v['frame'].values()):.3f}" for m, v in r["attack"].items()))
                if r["key"] == "avghead_q25":
                    print(f"PRIMARY 4 ({sc}): ->", useful(r["utility"], b["frame"][0]).replace("under the cap", "under the cap on full frames"))
                if r["key"] == "gaussian_r70_p15":
                    print(f"PRIMARY 5 ({sc}): ->", "the blur keeps faces detectable once the surroundings are there" if r["utility"] >= 0.5 else "it does not" if r["utility"] < 0.2 else "no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
