# Experiment log

One entry per run, newest at the bottom. Each run is a `run/<id>` branch; its
results land in `results/<id>/` on that branch (`status.md`, `summary.md`,
per-run JSONs, `run-logs/`). Rules for every change: same evaluation budget for
every method, never weaken the random-search baseline, never change scoring to
favour TextGrad. If scoring or budget changes, rerun the baseline too.

## 2026-12-12-a — original TextGrad loop vs random search
- 10 evals, 3 repeats, face scale 1.0 and 0.3, 40 WiderFace images, 100 LFW ids.
- Best P×U: scale 1.0 TextGrad 0.135 ± 0.096 vs random 0.450 ± 0.093; scale 0.3 0.484 ± 0.108 vs 0.490 ± 0.043.
- Why it lost: the variable was the whole pipeline text and the loss a GDPR critique, so the LLM wrote
  compliance YAML; the parser read stray numbers (kernel 2–10 px, confidence 0.03, "45% of face width"
  read as 45 pixelate blocks). It flip-flopped between pixelate-25 (utility 0) and gaussian-31 (privacy 0)
  and repeated configs.

## 2026-12-12-b — compact TextGrad (5 knobs, P×U objective, full score history) vs random
- Same settings as run a (random reproduced run a exactly, as expected for fixed seeds).
- Best P×U: scale 1.0 textgrad_compact 0.679 ± 0.015 vs random 0.450 ± 0.093; scale 0.3 0.713 ± 0.023 vs 0.490 ± 0.043.
  Hypervolume 0.789 ± 0.009 vs 0.503 ± 0.091 (1.0) and 0.810 ± 0.010 vs 0.610 ± 0.113 (0.3). Clear win at both scales.
- Converges to moderate blur with a stronger detector: gaussian ~70-80% of face width (RetinaFace/YuNet) at 96 px;
  gaussian ~23-25 px or pixelate 4-5 px blocks at 29 px. Still re-evaluates configs it already tried (wasted evals).
- API cost ~$0.125 per job ($0.75 for the batch). Budget: ~$3.53 of $14 spent.
- Next: tighter error bars (5 repeats), stronger free baselines (grid, optuna TPE), ablation of the textual-gradient step
  vs plain LLM proposal (OPRO-style), a dedup rule so the loop never re-evaluates a config.
- Added 2026-12-12: per-job API cap (PRIVGRAD_MAX_USD, default $0.25) and api_usage in every TextGrad result; total budget in experiments/budget.json ($4, account had ~$5).
- 2026-12-12 22:47: balance $12.22 after a $10 top-up, so run a cost ~$2.78 (~$0.46 per original TextGrad job). Budget raised to $14 total (keeps ~$1 margin); per-job cap raised to $0.40 so a job is not cut off mid-run.

## 2026-12-13 — analysis of 2026-12-12-b (`results/2026-12-12-b/analysis.md`, `analysis.png`)
- No parser misreads; TextGrad never picks Haar (random spends 14/30 evals per scale on it, 16/30 on recall < 0.5).
- **Confound:** 5 of the 6 best TextGrad configs use a blur strength random search cannot draw
  (its list has no pixelate block < 8 px, kernels only 15/31/45/75/101/151 px, 30/50/75/100% of face).
  At 29 px faces the sweet spot (pixelate 4–5 px, gaussian 21–25 px) is outside random's list, so the
  0.3 win may be search space, not search strategy. At 1.0 one repeat's best (RetinaFace, gaussian 75%) is in the list.
- 8/60 TextGrad evals repeat an earlier config exactly. All 12 jobs finished; $0.121–0.128 per TextGrad job.

## 2026-12-13-a — confirmation with fair baselines + the gradient ablation
- Methods, 10 evals, 5 repeats, both scales (50 jobs): textgrad_compact (unchanged, to confirm);
  opro (scripts/opro_search.py: one LLM call per step proposing the next config from the same
  objective and score history sorted worst-to-best, no critique/gradient; tests whether the textual
  gradient matters); random (unchanged coarse list, continuity); random_matched and tpe
  (scripts/search_baselines.py: uniform random and Optuna TPE over exactly the ranges textgrad_compact
  may write, scripts/search_space.py; TPE gets the shared initial config as a known trial, 3 random
  startup trials, then TPE on P×U). New baselines only strengthen the comparison; scoring unchanged.
- Estimated cost: 10 textgrad_compact × $0.126 + 10 opro × $0.40 (unknown, cap) = $5.26 upper bound;
  realistic ~$1.6 (opro is 1 call/step). Budget before: $3.53 of $14 spent ($2.78 untracked + $0.754 tracked).
