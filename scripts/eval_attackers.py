"""
eval_attackers.py -- do the settings survive an attacker who knows them?
========================================================================
Called by experiments/run_one.sh (method "attackers"). No LLM calls.

The threat model lets the adversary know the anonymizer and its parameters, but
the attacker every search was scored on ignores them: it compares anonymized
probes with CLEAR gallery photos. A better-informed attacker applies the same
anonymization to its own gallery photos first and compares like with like
("parrot" recognition, Newton, Sweeney and Malin 2005). This script scores four
attackers on the same probes and the same five gallery splits:
    clear / redetect     the attacker used in every search (must reproduce it)
    clear / oracle       landmarks from the clear frame
    matched / redetect   gallery photo at the probe's face size, same anonymization
    matched / oracle     both
for the 18 audit settings plus clear faces, and for the best configuration of every
committed random-start search in --runs (picked on the tuning score, as in eval_heldout.py).
The searches themselves are not rescored or changed: this is an audit of their output.
Jobs split the settings: repeat r takes every --parts-th one.

Usage:
    python scripts/eval_attackers.py --reid-scale 1.0 --part 0 --parts 10 \
        --runs results/2026-12-15-a --reid-gallery data/reid_gallery --out out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_heldout as eh  # noqa: E402
import textgrad_pipeline_v2 as tgp  # noqa: E402

ATTACKERS = ("clear_redetect", "clear_oracle", "matched_redetect", "matched_oracle")


def settings(runs, scale: float) -> list:
    """[(AnonSpec, [searches whose best configuration uses it])], deterministic order."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec
    from privacy_utility_sweep import grid

    out = {s.key: (s, []) for s in grid(False)}
    for run_dir in runs:
        for f in sorted(Path(run_dir).glob(f"*_x{scale:g}_r*.json")):
            r = json.loads(f.read_text())
            if "iterations" not in r or r.get("start_seed") is None:
                continue
            config, tuned, it = eh.best_config(r)
            d = tgp.parse_config_to_detector_spec(config)
            s = AnonSpec(d["blur_method"], d["blur_strength"], d["blur_mode"], d["padding"])
            out.setdefault(s.key, (s, []))[1].append({
                "run": Path(run_dir).name, "method": r["method"], "file": f.name, "best_iteration": it,
                "detector": d["detector_type"], "conf": d["conf_threshold"],
                **{k: tuned[k] for k in ("privacy_score", "utility_score", "recall")}})
    return list(out.values())


def split_accuracy(probe, gallery, ids, uniq, splits) -> list:
    """Top-1 accuracy per split; gallery[i] is item i's photo as the attacker enrols it."""
    uniq = np.array(uniq)
    return [float((uniq[(probe[p] @ gallery[g].T).argmax(1)] == ids[p]).mean()) for g, p in splits]


def attack(reid, spec) -> dict:
    """All four attackers on one setting. The matched gallery is the anonymized photo aligned on
    its clear landmarks, which the attacker has because the gallery photo is its own."""
    redetect, oracle, found = [], [], 0
    for _, frame, box, lmk in reid.items:
        anon = reid.anonymize(frame, box, spec)
        d = reid._detect(anon)
        found += d is not None and _iou(d[0], box) >= 0.5
        redetect.append(reid._align(anon, d[1]) if d is not None else reid._crop(anon, box))
        oracle.append(reid._align(anon, lmk))
    e_re, e_or = reid._embed(redetect), reid._embed(oracle)
    acc = {}
    for name in ATTACKERS:
        gal, probe = name.split("_")
        a = split_accuracy(e_re if probe == "redetect" else e_or, reid._gallery_emb if gal == "clear" else e_or,
                           reid.ids, reid.uniq, reid._splits)
        acc[name] = {"mean": float(np.mean(a)), "std": float(np.std(a)), "splits": a}
    return {"spec": asdict(spec), "key": spec.key, "utility": found / len(reid.items), "acc": acc}


def _iou(a, b):
    from privacy_pipeline.attacks.reid_eval import _iou as f
    return f(a, b)


def privacy(acc: float, recall: float, clear: float, chance: float) -> float:
    """End-to-end privacy, the formula of textgrad_pipeline_v2.measure_real_performance."""
    e2e = (1 - recall) * clear + recall * acc
    return float(min(1, max(0, 1 - (e2e - chance) / max(clear - chance, 1e-6))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    reid = ReIDEvaluator(args.reid_gallery, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                         scale=args.reid_scale, oracle=False)
    todo = settings(args.runs, args.reid_scale)
    res = {"method": "attackers", "reid_scale": args.reid_scale, "part": args.part, "parts": args.parts,
           "n_settings_total": len(todo), "n_faces": len(reid.items), "n_identities": len(reid.uniq),
           "chance": reid.chance, "clear_acc": reid.upper_bound, "results": []}
    for spec, searches in todo[args.part::args.parts]:
        r = attack(reid, spec)
        for s in searches:
            s["privacy"] = {a: privacy(r["acc"][a]["mean"], s["recall"], reid.upper_bound, reid.chance)
                            for a in ATTACKERS}
        r["searches"] = searches
        res["results"].append(r)
        print(f"{spec.key}: utility {r['utility']:.3f} " +
              " ".join(f"{a}={r['acc'][a]['mean']:.3f}" for a in ATTACKERS), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
