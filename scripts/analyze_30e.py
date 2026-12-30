"""
analyze_30e.py -- pre-registered analysis for 2026-12-30-e (see experiments/LOG.md), written before the run
==========================================================================================================
    python scripts/analyze_30e.py results
Full ChokePoint frames. Grid settings that keep half of the faces detectable and hold plain ArcFace and its linear head to 10 % in 30-d: all nine at native
size, and at 29 px the ten of 38 with the lowest rate. face(setting) = the best of plain, matched and trained on the aligned crop, before and
after restoration, single frames. wide = the same on the view of 3 face widths, ArcFace and ResNet-50.
PRIMARY 1 (per size): at least one setting with U >= 0.50 and face <= 0.10 -> "a blur or pixelation setting stays useful under the cap on this video, as far
  as the face goes"; all with U >= 0.50 above 0.12 -> "none does"; else no claim.
PRIMARY 2 (per size): wide > 0.12 for every setting with U >= 0.50 and face <= 0.10 -> "what surrounds the face names people above the cap under each of them";
  else no claim (not evaluable if primary 1 finds none).
Reported whatever they show: tracks, every cell. The settings were chosen on the same 25 people, so a rate near the bar is optimistic.
"""
import glob
import json
import sys


def main(root="results"):
    for sc in ("1", "0.3"):
        rows = []
        for f in sorted(glob.glob(f"{root}/2026-12-30-e/r30e_x{sc}_r*.json"), key=lambda f: int(f.rsplit("_r", 1)[1][:-5])):
            for r in json.load(open(f)).get("results", []):
                b = lambda ms, u: max(x["acc"] for m in ms for x in r["attack"][m][u].values())      # noqa: E731
                rows.append((r["key"], r["utility"], b(("aligned",), "frame"), b(("aligned", "restored"), "frame"), b(("aligned", "restored"), "track"),
                             b(("arcface_v3", "resnet50_v3"), "frame"), b(("arcface_v3", "resnet50_v3"), "track")))
        print(f"\n## scale {sc}: {len(rows)} settings\n  key  U  face before  face  face(track)  wide  wide(track)")
        for r in sorted(rows, key=lambda r: r[3]):
            print("  " + r[0].ljust(20) + " ".join(f"{v:.3f}" for v in r[1:]))
        if rows:
            U = [r for r in rows if r[1] >= 0.50]
            ok = [r for r in U if r[3] <= 0.10]
            print(f"PRIMARY 1 ({sc}): {len(ok)} of {len(U)} ->", "a blur or pixelation setting stays useful under the cap on this video, as far as the face goes" if ok
                  else "none does" if all(r[3] > 0.12 for r in U) else "no claim")
            if ok:
                print(f"PRIMARY 2 ({sc}): lowest wide {min(r[5] for r in ok):.3f} ->", "what surrounds the face names people above the cap under each of them" if all(r[5] > 0.12 for r in ok) else "no claim")


if __name__ == "__main__":
    main(*sys.argv[1:])
