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
  tpe_nohaar      the same TPE with the Haar detector removed from the space: the
                  LLM never picks Haar, so this stronger baseline tests how much of
                  its lead is only that piece of prior knowledge. A Haar start still
                  counts as evaluation 0 but cannot be fed to the sampler. Added
                  2026-12-15 for plan 2026-12-15-b.

  sweep       no search: the detector is fixed at RetinaFace with its library default
              threshold 0.5 and padding 15 px; 5 evenly spaced strengths of relative
              gaussian (10..150 % of face width) and 5 of relative pixelation (2..16
              blocks) are evaluated. Deterministic. Added 2026-12-18 for plan
              2026-12-18-a (mock review 1, M3: "a row of the audit table ties the search").
  bisect      coarse-to-fine on strength with the same fixed detector: per relative
              family, 3 points at the quarters of the range, then 2 points halfway
              between the best one and its neighbours (5 evaluations per family).
              Assumes P x U is unimodal in strength. Deterministic. Added 2026-12-18.
  tpe_seeded  TPE whose first 3 evaluations are practitioner defaults (DEFAULTS below,
              written before any of these runs and not taken from LLM proposals), then
              TPE for the rest, all shown the start. Added 2026-12-18 (M3: "the
              baselines lack the prior the model has").

  --objective capped --cap C (2026-12-21, mock review S3): instead of privacy x utility the
              search maximizes utility among settings whose end-to-end re-ID (with the
              trained attacker: the better of plain and trained) is at most C; a setting
              above the cap scores -(re-ID - C), below every feasible one. Used by tpe,
              tpe_seeded and bisect; random and sweep do not use the objective.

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
import trained_objective  # noqa: E402


OBJECTIVE = {"name": "pxu", "cap": None}


def objective(m, kind=None, cap=None):
    """Value a search maximizes for one measurement m (see --objective)."""
    kind = kind or OBJECTIVE["name"]
    cap = OBJECTIVE["cap"] if cap is None else cap
    if kind == "pxu":
        return m["privacy_score"] * m["utility_score"]
    e2e = m["reid"]["end_to_end_reid"]
    return m["utility_score"] if e2e <= cap else -(e2e - cap)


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


def point_of_spec(spec):
    """Nearest search_space point to a parsed config (LLM proposals may carry fractional
    strengths such as 10.4 blocks); used to show LLM evaluations to TPE in opro_tpe."""
    form = f"{spec['blur_method']}_{spec['blur_mode']}"
    if spec["blur_method"] == "solid":
        form, s = "solid_absolute", 0
    else:
        lo, hi = sp.FORMS[sp.form_of(form)]
        s = int(min(hi, max(lo, round(spec["blur_strength"]))))
        if form == "gaussian_absolute" and s % 2 == 0:
            s += 1 if s < hi else -1
    return {"det": spec["detector_type"],
            "conf": round(min(sp.CONF_RANGE[1], max(sp.CONF_RANGE[0], spec["conf_threshold"])), 2),
            "pad": int(min(sp.PAD_RANGE[1], max(sp.PAD_RANGE[0], spec["padding"]))),
            "form": form, "strength": s}


def run_tpe(args, score, results, initial_m, prior=None, detectors=None):
    """prior: [(point, P x U)] already evaluated, shown to the sampler (default: the start only).
    detectors: restrict the detector knob (default: all)."""
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    detectors = list(detectors or sp.DETECTORS)
    if prior is None:
        prior = [(sp.start_point(getattr(args, "start_seed", None)), objective(initial_m))]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4, multivariate=True, group=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def strength_param(form):
        lo, hi = sp.FORMS[sp.form_of(form)]
        if form == "gaussian_absolute":       # odd kernels only: K = 2k + 1
            return f"k_{form}", IntDistribution((lo - 1) // 2, (hi - 1) // 2)
        return f"s_{form}", IntDistribution(lo, hi)

    def point_from(trial):
        p = {"det": trial.suggest_categorical("det", detectors),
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

    for q, value in prior:
        if q["det"] not in detectors:
            continue
        params = {"det": q["det"], "conf": q["conf"], "pad": q["pad"], "form": q["form"]}
        dists = {"det": CategoricalDistribution(detectors),
                 "conf": FloatDistribution(*sp.CONF_RANGE, step=0.01),
                 "pad": IntDistribution(*sp.PAD_RANGE),
                 "form": CategoricalDistribution(sp.FORM_NAMES)}
        if q["form"] != "solid_absolute":
            name, dist = strength_param(q["form"])
            params[name] = (q["strength"] - 1) // 2 if q["form"] == "gaussian_absolute" else q["strength"]
            dists[name] = dist
        study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=value))
    done = len(results["iterations"])
    for i in range(args.evals):
        t0 = time.time()
        trial = study.ask()
        p = point_from(trial)
        m = score(p)
        study.tell(trial, objective(m))
        record(results, done + i + 1, p, m, t0)


FIXED_DET = {"det": "retinaface", "conf": 0.5, "pad": 15}
SWEEP_FAMILIES = ("gaussian_relative", "pixelate_relative")
DEFAULTS = [  # practitioner defaults for tpe_seeded, fixed 2026-12-18 before any run
    {"det": "retinaface", "conf": 0.5, "pad": 15, "form": "gaussian_relative", "strength": 70},
    {"det": "retinaface", "conf": 0.5, "pad": 15, "form": "pixelate_relative", "strength": 8},
    {"det": "yunet", "conf": 0.45, "pad": 15, "form": "gaussian_absolute", "strength": 45},
]


def sweep_points(evals):
    """evals // 2 evenly spaced strengths per relative family (the first family takes an odd one)."""
    pts = []
    for j, form in enumerate(SWEEP_FAMILIES):
        k = evals // 2 + (evals % 2 if j == 0 else 0)
        lo, hi = sp.FORMS[sp.form_of(form)]
        for i in range(k):
            s = lo if k == 1 else round(lo + i * (hi - lo) / (k - 1))
            pts.append({**FIXED_DET, "form": form, "strength": int(s)})
    return pts


def run_sweep(args, score, results):
    for i, p in enumerate(sweep_points(args.evals)):
        t0 = time.time()
        record(results, i + 1, p, score(p), t0)


def bisect_family(form, n, evaluate):
    """Coarse-to-fine on one family's strength with n evaluations; returns nothing, calls evaluate(point)."""
    lo, hi = sp.FORMS[sp.form_of(form)]
    seen = {}

    def f(s):
        s = int(min(hi, max(lo, round(s))))
        if s not in seen and len(seen) < n:
            seen[s] = evaluate({**FIXED_DET, "form": form, "strength": s})
        return seen.get(s, float("-inf"))

    for q in (0.25, 0.5, 0.75):
        f(lo + q * (hi - lo))
    step = (hi - lo) / 4
    while len(seen) < n and step >= 1:
        step /= 2
        best = max(seen, key=seen.get)
        for s in (best - step, best + step):
            if len(seen) < n:
                f(s)
    # tiny ranges: fill any remaining budget with unseen integers nearest the best
    while len(seen) < n and len(seen) < hi - lo + 1:
        best = max(seen, key=seen.get)
        cand = min((s for s in range(lo, hi + 1) if s not in seen), key=lambda s: abs(s - best))
        f(cand)


def run_bisect(args, score, results):
    n = {SWEEP_FAMILIES[0]: args.evals - args.evals // 2, SWEEP_FAMILIES[1]: args.evals // 2}

    def evaluate(p):
        t0 = time.time()
        m = score(p)
        record(results, len(results["iterations"]) + 1, p, m, t0)
        return objective(m)

    for form in SWEEP_FAMILIES:
        bisect_family(form, n[form], evaluate)


def run_tpe_seeded(args, score, results, initial_m):
    prior = [(sp.start_point(args.start_seed), objective(initial_m))]
    for p in DEFAULTS[:args.evals]:
        t0 = time.time()
        m = score(p)
        record(results, len(results["iterations"]) + 1, p, m, t0)
        prior.append((p, objective(m)))
    rest = args.evals - len(results["iterations"])
    if rest > 0:
        run_tpe(argparse.Namespace(**{**vars(args), "evals": rest}), score, results, initial_m, prior=prior)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["random_matched", "tpe", "tpe_nohaar", "lhs", "sweep", "bisect", "tpe_seeded"], required=True)
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-seed", type=int, default=None,
                    help="start from search_space.start_point(seed) instead of the shared INITIAL")
    ap.add_argument("--sample-size", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--objective", choices=["pxu", "capped"], default="pxu")
    ap.add_argument("--cap", type=float, default=0.10, help="re-ID cap for --objective capped")
    trained_objective.add_args(ap)
    args = ap.parse_args()
    OBJECTIVE.update(name=args.objective, cap=args.cap if args.objective == "capped" else None)

    reid = trained_objective.make_reid(args, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx")
    sample = tgp._load_grounding_sample(args.sample_size, 42)  # same sample as every method

    def score(p):
        return tgp.measure_real_performance(sp.text(p), sample, reid=reid)

    initial_m = score(sp.start_point(args.start_seed))
    results = {"method": args.method + ("_capped" if args.objective == "capped" else "") + ("_trained" if args.attacker == "trained" else ""),
               "objective": args.objective, "cap": OBJECTIVE["cap"], "attacker": args.attacker, "seed": args.seed, "start_seed": args.start_seed,
               "reid_scale": args.reid_scale,
               "sample_size": args.sample_size,
               "initial": {k: v for k, v in initial_m.items() if k not in ("spec", "reid")},
               "iterations": []}
    if args.method == "random_matched":
        run_random(args, score, results)
    elif args.method == "lhs":
        run_lhs(args, score, results)
    elif args.method == "sweep":
        run_sweep(args, score, results)
    elif args.method == "bisect":
        run_bisect(args, score, results)
    elif args.method == "tpe_seeded":
        run_tpe_seeded(args, score, results, initial_m)
    else:
        run_tpe(args, score, results, initial_m,
                detectors=[d for d in sp.DETECTORS if d != "haar_cascade"] if args.method == "tpe_nohaar" else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
