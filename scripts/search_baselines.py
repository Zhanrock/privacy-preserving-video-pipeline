"""
search_baselines.py -- free (no-LLM) baselines over the LLM loops' own space
============================================================================
Called by experiments/run_one.sh (methods "random_matched" and "tpe").

  random_matched  uniform random search over search_space (the exact ranges
                  textgrad_compact may write), not the coarse list of
                  random_search_baseline.py
  lhs             Latin hypercube design over the same space (the space-filling,
                  grid-like baseline: at 10 evaluations a factorial grid over five
                  knobs cannot have more than one level for most knobs, so a
                  stratified design is the fair "grid"). Each of the five knobs
                  (detector, conf, padding, form, strength-within-form) is cut into
                  --evals strata and every stratum is used exactly once. Added
                  2026-12-14 for plan 2026-12-14-b.
  tpe             Optuna's TPE sampler over the same space, maximizing
                  privacy x utility (the objective textgrad_compact is given).
                  The shared initial config is fed in as a known trial, as the
                  LLM loops also see it; 3 more random startup trials, then TPE.

Same budget convention as textgrad_compact: the initial config is measured
once and stored under "initial"; "iterations" holds the --evals new configs.
Scoring is the identical textgrad_pipeline_v2.measure_real_performance path.

Usage:
    python scripts/search_baselines.py --method tpe --reid-gallery data/reid_gallery \
        --evals 10 --seed 0 --reid-scale 1.0 --out out.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import search_space as sp  # noqa: E402
import textgrad_pipeline_v2 as tgp  # noqa: E402


def record(results, i, p, m, t0):
    results["iterations"].append({
        "iteration": i, "duration_seconds": round(time.time() - t0, 2), "point": p,
        "config": sp.text(p), "measured": {k: v for k, v in m.items() if k not in ("spec", "reid")},
        "reid": m["reid"], "detector_spec": m["spec"],
    })
    print(f"iter {i}: {p} privacy={m['privacy_score']:.3f} utility={m['utility_score']:.3f}", flush=True)


def run_random(args, score, results):
    rng = random.Random(1000 + args.seed)
    for i in range(args.evals):
        t0 = time.time()
        p = sp.sample(rng)
        record(results, i + 1, p, score(p), t0)


def lhs_points(n, seed):
    """n points of a Latin hypercube over search_space, seeded. Pure numpy-free Python so the
    runner needs nothing new. Categorical knobs map a stratified u in [0, 1) to floor(u * k)."""
    rng = random.Random(5000 + seed)
    cols = []
    for _ in range(5):
        perm = list(range(n))
        rng.shuffle(perm)
        cols.append([(perm[i] + rng.random()) / n for i in range(n)])
    pts = []
    for i in range(n):
        u_det, u_conf, u_pad, u_form, u_s = (c[i] for c in cols)
        form = sp.FORM_NAMES[min(int(u_form * len(sp.FORM_NAMES)), len(sp.FORM_NAMES) - 1)]
        lo, hi = sp.FORMS[sp.form_of(form)]
        s = lo + min(int(u_s * (hi - lo + 1)), hi - lo)
        if form == "gaussian_absolute" and s % 2 == 0:
            s += 1 if s < hi else -1
        pts.append({"det": sp.DETECTORS[min(int(u_det * len(sp.DETECTORS)), len(sp.DETECTORS) - 1)],
                    "conf": round(sp.CONF_RANGE[0] + u_conf * (sp.CONF_RANGE[1] - sp.CONF_RANGE[0]), 2),
                    "pad": sp.PAD_RANGE[0] + min(int(u_pad * (sp.PAD_RANGE[1] - sp.PAD_RANGE[0] + 1)),
                                                 sp.PAD_RANGE[1] - sp.PAD_RANGE[0]),
                    "form": form, "strength": s})
    return pts


def run_lhs(args, score, results):
    for i, p in enumerate(lhs_points(args.evals, args.seed)):
        t0 = time.time()
        record(results, i + 1, p, score(p), t0)


def run_tpe(args, score, results, initial_m):
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4, multivariate=True, group=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def strength_param(form):
        lo, hi = sp.FORMS[sp.form_of(form)]
        if form == "gaussian_absolute":       # odd kernels only: K = 2k + 1
            return f"k_{form}", IntDistribution((lo - 1) // 2, (hi - 1) // 2)
        return f"s_{form}", IntDistribution(lo, hi)

    def point_from(trial):
        p = {"det": trial.suggest_categorical("det", sp.DETECTORS),
             "conf": trial.suggest_float("conf", *sp.CONF_RANGE, step=0.01),
             "pad": trial.suggest_int("pad", *sp.PAD_RANGE),
             "form": trial.suggest_categorical("form", sp.FORM_NAMES)}
        if p["form"] == "solid_absolute":
            p["strength"] = 0
        else:
            name, dist = strength_param(p["form"])
            v = trial.suggest_int(name, dist.low, dist.high)
            p["strength"] = 2 * v + 1 if p["form"] == "gaussian_absolute" else v
        p["conf"] = round(p["conf"], 2)
        return p

    ini = sp.start_point(getattr(args, "start_seed", None))
    params = {"det": ini["det"], "conf": ini["conf"], "pad": ini["pad"], "form": ini["form"]}
    dists = {"det": CategoricalDistribution(sp.DETECTORS),
             "conf": FloatDistribution(*sp.CONF_RANGE, step=0.01),
             "pad": IntDistribution(*sp.PAD_RANGE),
             "form": CategoricalDistribution(sp.FORM_NAMES)}
    if ini["form"] != "solid_absolute":
        name, dist = strength_param(ini["form"])
        params[name] = (ini["strength"] - 1) // 2 if ini["form"] == "gaussian_absolute" else ini["strength"]
        dists[name] = dist
    study.add_trial(optuna.trial.create_trial(
        params=params, distributions=dists,
        value=initial_m["privacy_score"] * initial_m["utility_score"]))
    for i in range(args.evals):
        t0 = time.time()
        trial = study.ask()
        p = point_from(trial)
        m = score(p)
        study.tell(trial, m["privacy_score"] * m["utility_score"])
        record(results, i + 1, p, m, t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["random_matched", "tpe", "lhs"], required=True)
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-seed", type=int, default=None,
                    help="start from search_space.start_point(seed) instead of the shared INITIAL")
    ap.add_argument("--sample-size", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    reid = ReIDEvaluator(args.reid_gallery, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                         scale=args.reid_scale, oracle=False)
    sample = tgp._load_grounding_sample(args.sample_size, 42)  # same sample as every method

    def score(p):
        return tgp.measure_real_performance(sp.text(p), sample, reid=reid)

    initial_m = score(sp.start_point(args.start_seed))
    results = {"method": args.method, "seed": args.seed, "start_seed": args.start_seed,
               "reid_scale": args.reid_scale,
               "sample_size": args.sample_size,
               "initial": {k: v for k, v in initial_m.items() if k not in ("spec", "reid")},
               "iterations": []}
    if args.method == "random_matched":
        run_random(args, score, results)
    elif args.method == "lhs":
        run_lhs(args, score, results)
    else:
        run_tpe(args, score, results, initial_m)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
