"""
eval_scaled.py -- do the results hold with every LFW person and other recognizers?
=================================================================================
Called by experiments/run_one.sh (method "scaled"). No LLM calls.

All searches so far were scored on 100 LFW people with one recognizer (ArcFace
buffalo_l). This rescores the audit settings and the best configuration of every
search in --runs with:
  people       every LFW person with >= 2 photos (about 1,680), first two photos.
               Photo 0 is the clear gallery and photo 1 the probe, then swapped.
  recognizers  arcface   ResNet-50, WebFace600K, ArcFace loss   (insightface)
               facenet   Inception-ResNet-v1, VGGFace2          (facenet-pytorch)
               sface     MobileFaceNet, SFace loss              (OpenCV zoo)
  attackers    raw_clear    clear gallery against anonymized probe
               raw_matched  gallery photo anonymized like the probe
               trained      LDA head (eval_trained_attacker.fit, "lda_both") on anonymized
                            and clear photos of the OTHER half of the people; gallery and
                            probes are the half the head has not seen, so its gallery has
                            half the people. raw_clear_half is the fair comparison for it.
The head's hyper-parameters are fixed to the pair chosen most often on validation
people in run 2026-12-16-b, so nothing is selected here.
Hits are stored per person by index, without names, so the analysis can bootstrap over people.
Repeat r takes every --parts-th setting.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import recognizers as rec  # noqa: E402
from eval_trained_attacker import build_train_gallery, fit  # noqa: E402

HEAD = ("lda_both", (256, 1.0))


def hits(sim, gallery_ids, probe_ids):
    return gallery_ids[sim.argmax(1)] == probe_ids


def pack(h) -> str:
    """Boolean hits as hex, people in sorted order."""
    return np.packbits(np.asarray(h, bool)).tobytes().hex()


def unpack(s: str, n: int):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))[:n].astype(bool)


def score(anon, clear, people, folds) -> dict:
    """anon, clear: (2 photos, people, dims), unit rows, people in the same order in both photos.
    Returns {attacker: {"acc", "hits": [gallery 0 -> probe 1, gallery 1 -> probe 0]}}."""
    out = {k: np.zeros((2, len(people)), bool) for k in ("raw_clear", "raw_matched", "raw_clear_half", "trained")}
    for g in (0, 1):
        p = 1 - g
        out["raw_clear"][g] = hits(anon[p] @ clear[g].T, people, people)
        out["raw_matched"][g] = hits(anon[p] @ anon[g].T, people, people)
    for k in (0, 1):
        test, train = folds == k, folds != k
        head = fit(*HEAD, np.concatenate(anon[:, train]), np.concatenate(clear[:, train]), np.tile(people[train], 2))
        for g in (0, 1):
            p = 1 - g
            out["raw_clear_half"][g, test] = hits(anon[p][test] @ clear[g][test].T, people[test], people[test])
            out["trained"][g, test] = hits(head(anon[p][test], clear[g][test], anon[g][test]), people[test], people[test])
    return {k: {"acc": float(v.mean()), "hits": [pack(v[0]), pack(v[1])]} for k, v in out.items()}


def settings_at(runs, scale: float, budgets, methods) -> list:
    """Like eval_attackers.settings, but the best of the first T evaluations for every T in budgets, and only clear
    faces besides them. [(AnonSpec, [searches whose best-of-T configuration uses it])]"""
    import eval_heldout as eh
    import textgrad_pipeline_v2 as tgp
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    clear = AnonSpec("clear")
    out = {clear.key: (clear, [])}
    for run_dir in runs:
        for f in sorted(Path(run_dir).glob(f"*_x{scale:g}_r*.json")):
            r = json.loads(f.read_text())
            if r.get("method") not in methods or r.get("start_seed") is None:
                continue
            for t in budgets:
                if len(r["iterations"]) < t:
                    continue
                config, tuned, it = eh.best_config({**r, "iterations": r["iterations"][:t]})
                d = tgp.parse_config_to_detector_spec(config)
                s = AnonSpec(d["blur_method"], d["blur_strength"], d["blur_mode"], d["padding"])
                out.setdefault(s.key, (s, []))[1].append({
                    "run": Path(run_dir).name, "method": r["method"], "file": f.name, "evals": t, "best_iteration": it,
                    "detector": d["detector_type"], "conf": d["conf_threshold"],
                    **{k: tuned[k] for k in ("privacy_score", "utility_score", "recall")}})
    return list(out.values())


def strength_grid() -> list:
    """Clear faces, a solid mask and a regular grid of face-relative blur and pixelation strengths at three paddings
    (run 2026-12-21-b): the settings do not come from any search, so nothing here was selected on earlier scores."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    out = [AnonSpec("clear"), AnonSpec("solid")]
    for pad in (0, 8, 15):
        out += [AnonSpec("gaussian", k, "relative", pad) for k in range(50, 125, 5)]
        out += [AnonSpec("pixelate", n, "relative", pad) for n in range(4, 13)]
    return [(s, []) for s in out]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--runs", type=Path, nargs="+", default=[])
    ap.add_argument("--grid", action="store_true", help="score strength_grid() instead of the settings of --runs")
    ap.add_argument("--extra", action="store_true", help="score extra_anonymizers.extra_grid() (DP-Pix, deface; run 2026-12-26-a)")
    ap.add_argument("--opacity", action="store_true", help="score extra_anonymizers.opacity_grid() (semi-transparent masks; run 2026-12-29-b)")
    ap.add_argument("--detect-only", action="store_true", help="with --keys: no recognizers; the key \"grid\" stands for all of strength_grid() (run 2026-12-30-f)")
    ap.add_argument("--keys", nargs="+", default=[], help="score these setting keys and count re-detections by RetinaFace and Haar cascades too (run 2026-12-30-a)")
    ap.add_argument("--jpeg", action="store_true", help="with --opacity: score opacity_jpeg_grid() instead (run 2026-12-29-c)")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--recognizers", nargs="+", default=list(rec.NAMES))
    ap.add_argument("--budgets", type=int, nargs="+", default=None, help="best of the first T evaluations; default: whole search")
    ap.add_argument("--methods", nargs="+", default=["opro_dedup", "opro_explore", "tpe", "random_matched"], help="with --budgets")
    ap.add_argument("--max-people", type=int, default=None, help="smoke tests only")
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if bool(args.runs) + args.grid + args.extra + args.opacity + bool(args.keys) != 1:
        ap.error("give exactly one of --runs, --grid, --extra, --opacity")
    t0 = time.time()

    from eval_attackers import settings
    import extra_anonymizers as xa
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator, _iou

    class Faces(ReIDEvaluator):           # loading and detection only; embeddings come from `recognizers`
        def evaluate(self, spec):
            return {"attack_acc": float("nan")}

        def _embed(self, crops, batch=32):
            self.clear_crops = crops
            return np.zeros((len(crops), 1))

        def anonymize(self, frame, box, spec):
            if isinstance(spec, xa.ExtraSpec):
                return xa.anonymize(frame, box, spec)
            return super().anonymize(frame, box, spec)

    folder = Path(tempfile.mkdtemp()) / "all"
    n = build_train_gallery(args.lfw, folder, set(), min_photos=2, cap=2)
    faces = Faces(folder, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                  scale=args.reid_scale, max_identities=args.max_people, oracle=False)
    # a person counts only if a face was found in both photos
    people = np.array([u for u in faces.uniq if (faces.ids == u).sum() == 2])
    order = np.array([np.where(faces.ids == u)[0] for u in people]).T      # (2, people)
    folds = np.random.default_rng(0).permutation(len(people)) % 2
    tuning = {p.name for p in (REPO_ROOT / "data" / "reid_gallery").iterdir() if p.is_dir()}
    print(f"{n} people, {len(people)} with a face found in both photos, {time.time() - t0:.0f}s", flush=True)

    emb, missing = {}, {}
    for r in args.recognizers:
        try:
            emb[r] = rec.load(r)
        except Exception as e:            # a missing recognizer must not cost the others their result
            missing[r] = f"{type(e).__name__}: {e}"[:300]
            print("MISSING", r, missing[r], flush=True)
    assert emb and ("arcface" in emb or "arcface" not in args.recognizers), "the searches' own recognizer is required"
    clear = {r: e(faces.clear_crops)[order] for r, e in emb.items()}
    if args.keys:
        from eval_finetuned_attacker import parse_key
        from privacy_pipeline.anonymizer.detectors import create_face_detector

        others = {d: create_face_detector(d, padding=0) for d in ("retinaface", "haar_cascade")}
    if args.keys == ["grid"]:
        args.keys = [s.key for s, _ in strength_grid() if s.method not in ("clear", "solid")]
    todo = [(parse_key(k), []) for k in args.keys] if args.keys else [(s, []) for s in (xa.extra_grid() if args.extra else xa.opacity_jpeg_grid() if args.jpeg else xa.opacity_grid())] if args.extra or args.opacity else strength_grid() if args.grid else (settings_at(args.runs, args.reid_scale, args.budgets, args.methods) if args.budgets else settings(args.runs, args.reid_scale))
    res = {"method": "scaled", "reid_scale": args.reid_scale, "part": args.part, "parts": args.parts,
           "n_settings_total": len(todo), "n_people": len(people), "n_people_found": n, "chance": 1 / len(people),
           "median_face_px": faces.face_px, "head": HEAD, "missing_recognizers": missing, "folds": folds.tolist(),
           "in_tuning_gallery": [str(p) in tuning for p in people], "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mine = todo[args.part::args.parts]
    if mine and mine[0][0].method != "clear":            # every part needs the clear-face rate for P
        from privacy_pipeline.attacks.reid_eval import AnonSpec
        mine = [(AnonSpec("clear"), [])] + mine
    for spec, searches in mine:
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit, stopping", flush=True)
            break
        crops, found, seen = [], np.zeros(len(faces.items), bool), {}
        for i, (_, frame, box, _) in enumerate(faces.items):
            a = faces.anonymize(frame, box, spec)
            d = faces._detect(a)
            found[i] = d is not None and _iou(d[0], box) >= 0.5
            crops.append(faces._align(a, d[1]) if d is not None else faces._crop(a, box))
            for k, o in (others.items() if args.keys else ()):
                seen.setdefault(k, []).append(any(_iou((q.x, q.y, q.w, q.h), box) >= 0.5 for q in o.detect(a)))
        r = {"spec": asdict(spec), "key": spec.key, "utility": float(found[order].mean()),
             "found": [pack(found[order[0]]), pack(found[order[1]])], "searches": searches, "other_detectors": {k: float(np.array(v)[order].mean()) for k, v in seen.items()}, "other_found": {k: [pack(np.array(v)[order[g]]) for g in (0, 1)] for k, v in seen.items()}, "recognizers": {}}
        for name, e in (() if args.detect_only else emb.items()):
            r["recognizers"][name] = score(e(crops)[order], clear[name], people, folds)
        res["results"].append(r)
        res["complete"] = len(res["results"]) == len(mine)
        args.out.write_text(json.dumps(res, default=str))
        print(f"{spec.key}: utility {r['utility']:.3f} " + " | ".join(
            f"{k} " + " ".join(f"{a}={x['acc']:.3f}" for a, x in v.items()) for k, v in r["recognizers"].items())
            + f" [{time.time() - t0:.0f}s]", flush=True)
    if not mine:                                          # more parts than settings: an empty part is complete
        res["complete"] = True
        args.out.write_text(json.dumps(res, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
