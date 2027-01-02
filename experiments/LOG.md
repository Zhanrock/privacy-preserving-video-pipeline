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

## 2026-12-13 — results of 2026-12-13-a (`results/2026-12-13-a/analysis.md`, `analysis.png`)
- Best P×U, mean ± sd (median), 5 repeats:
  - 29 px: textgrad_compact 0.667 ± 0.020 (0.673) vs random_matched 0.362 ± 0.169 (0.294), TPE 0.309 ± 0.187 (0.138),
    random 0.490 ± 0.051 (0.486), OPRO 0.371 ± 0.000. Every textgrad repeat (worst 0.631) beats every random and OPRO
    repeat; one-sided Mann–Whitney p ≤ 0.008 vs each. **Clear win, and the run-b search-space confound is gone.**
  - 96 px: textgrad_compact 0.596 ± 0.182 (0.681) vs random_matched 0.477 ± 0.183 (0.589), TPE 0.325 ± 0.238 (0.142),
    random 0.442 ± 0.117 (0.488), OPRO 0.655 ± 0.000. 4/5 repeats at 0.66–0.70, one stuck at 0.234
    (RetinaFace + absolute pixelation, walked 7–15 px across a cliff and never tried a useful gaussian).
    p = 0.047 vs random_matched, 0.065 vs OPRO, 0.071 vs random. **Better median, not yet established.**
- OPRO (no gradient step) ties at 96 px but locks onto Haar at 29 px in all 5 repeats; its repeats are nearly
  identical at T = 0.7, so its spread understates its variance.
- **Parser bug:** a strength line written as the template plus a value (`N blocks across the face = 8`) was scored as
  pixelate 25 px. 10/50 OPRO and 4/50 textgrad_compact evals here, and 5/60 textgrad_compact evals in run 2026-12-12-b
  (all at 0.3; the run-b analysis said "no parser misreads", which was wrong). Only the LLM methods were hit (baseline
  configs parse correctly), so it cost TextGrad evaluations and never favoured it.
- Cost: textgrad_compact $0.121–0.132/job ($1.258), OPRO $0.0107/job ($0.107); run total $1.365.
- Budget: $4.90 of $14 spent ($2.78 untracked + $2.12 tracked), $9.10 left.

## 2026-12-13-b — parser fix, dedup variant, OPRO at T = 1.0, all baselines rerun
- Fix: `parse_config_to_detector_spec` also reads `... blocks across the face = N` and `... % of face width = P`
  (tests added; re-parsing every committed config changes exactly the 19 misread LLM evals and nothing else).
  The scoring path changed, so every baseline is rerun in this plan.
- Methods, 10 evals, 5 repeats, both scales (70 jobs): textgrad_compact (unchanged except the fix: does it hold up and
  does the 96 px failure recur?); textgrad_compact_dedup (if a proposal exactly repeats an evaluated config, tell the
  loop and re-ask up to 2 times before spending the evaluation; same evaluation budget; targets the 11/100 wasted
  evals); opro (unchanged) and opro_t1 (T = 1.0, so the no-gradient ablation is not lost to low sampling diversity);
  random, random_matched, tpe (unchanged, rerun). No grid search: at 10 evals a grid is a seeded subset of a lattice,
  which is what `random` (coarse list) already is.
- Estimated cost: 10 textgrad_compact × $0.126 + 10 dedup × $0.40 (unknown, cap) + 20 OPRO × $0.011 = $5.48 upper
  bound, ~$2.8 realistic. $4.90 + $5.48 = $10.38 ≤ $14.
- 2026-12-14: total budget lowered from $14 to $12.5; $1.5 moved to the release-gate experiments in Zhanrock/mlops-safety-metric-pipeline (same API account).

## 2026-12-14 — results of 2026-12-13-b (`results/2026-12-13-b/analysis.md`, `analysis.png`)
- Best P×U, mean ± sd (median), 5 repeats; p = one-sided Mann–Whitney, textgrad_compact_dedup greater:
  - 96 px: dedup 0.676 ± 0.024 (0.679), textgrad_compact 0.652 ± 0.018, OPRO 0.657 ± 0.004 (p 0.10),
    OPRO T 1.0 0.657 ± 0.006 (p 0.10), random_matched 0.477 (p 0.008), TPE 0.325 (p 0.004), random 0.442 (p 0.004).
  - 29 px: dedup 0.698 ± 0.045 (0.711), textgrad_compact 0.665 ± 0.031, OPRO 0.638 ± 0.018 (p 0.018),
    OPRO T 1.0 0.643 ± 0.020 (p 0.028), random_matched 0.362 (p 0.018), TPE 0.269 (p 0.018), random 0.490 (p 0.006).
- **LLM-guided search beats random and TPE at both face sizes; the 96 px failure of run a did not recur**
  (10/10 TextGrad repeats at 0.630–0.710). Free baselines reproduced run a exactly.
- **Gradient vs plain LLM proposer: tie at 96 px, modest edge at 29 px**, but OPRO is near-deterministic even at
  T = 1.0 (same first proposal in 5/5 repeats, 2–4 distinct configs per later step), so its sd and the p-values
  against it overstate the evidence.
- **Run a's "OPRO locks onto Haar at 29 px" was a parser artefact** (its misread first step); with the fix OPRO used
  Haar 0 times. The paper's claim that the gradient step matters on small faces is withdrawn (fixed on paper/draft).
- Dedup fired 2× at 96 px, 10× at 29 px; it removes repeats (1 vs 11 per 100 evals) and costs ~$0.02/job more;
  dedup vs no dedup not distinguishable (p 0.075 / 0.15).
- OPRO is faster early (mean best 0.64 after 5 evals at both scales vs 0.47–0.59 for TextGrad), TextGrad better by eval 10.
- One more parser misread: `N blocks across the face 6` (no `=`) scored as pixelate 25 px (textgrad_compact x1 r0 step 3).
  1/200 LLM evals; re-parsing every committed config with the new regex changes exactly the 20 known misreads
  (5 in 12-b, 14 in 13-a, 1 in 13-b), all LLM evals, no baseline config.
- Cost $2.931: textgrad_compact $0.123–0.135/job, dedup $0.124–0.208 (mean $0.143), OPRO $0.011.
- Budget: $7.83 of $12.50 spent ($2.78 untracked + $5.05 tracked), $4.67 left.

## 2026-12-14-a — random starts, OPRO with the same no-repeat rule, 5 new repeats
- Every method of repeat r starts from the same seeded random configuration (`search_space.start_point(2000 + r)`,
  uniform over the shared space, solid fill excluded because its text has no strength line), instead of the shared
  Haar/gaussian-31 start. Why: OPRO is near-deterministic from a fixed start, so its repeats were not independent;
  random starts give every method real between-repeat variance and test robustness to the start. Free baselines use
  new seeds (`seed_offset` 5), so these are 5 new repeats for them too.
- Methods (10 evals, 5 repeats, both scales, 50 jobs): textgrad_compact_dedup; opro (unchanged); opro_dedup (same
  re-ask-on-repeat rule as TextGrad, so the gradient ablation is not confounded with dedup; per-job cap $0.06 in
  run_one.sh); random_matched, tpe. Coarse `random` dropped: it searches a different (coarse) space, is superseded by
  random_matched, and its script cannot take the random start.
- Parser accepts `... across the face N` without `=`; scoring path changed, so all baselines are rerun in this plan.
  `summarize_search.py` prepends each run's own start when `start_seed` is set (old summaries unchanged, checked on 13-b).
- Estimated cost: 10 dedup × $0.143 + 10 opro × $0.011 + 10 opro_dedup × $0.06 (cap; realistic ~$0.015) = $2.14
  upper bound, ~$1.7 realistic. $7.83 + $2.14 = $9.97 ≤ $12.50.
- 2026-12-14 00:2x UTC: the workflow claimed this plan at 00:19 on the first push. A follow-up commit pushed after the
  start only makes `search_baselines.run_tpe` default `start_seed` to None when a caller's args lack it (an existing
  unit test builds args by hand); run_one.sh always passes the argparse value, so the experiment's behaviour is the
  same whichever of the two commits a job checked out.

## 2026-12-14 — results of 2026-12-14-a (`results/2026-12-14-a/analysis.md`, `analysis.png`)
- Best P×U, mean ± sd (median), 5 repeats, every method of repeat r from the same random start; p = one-sided
  Mann–Whitney, opro_dedup greater:
  - 96 px: opro_dedup 0.650 ± 0.018 (0.655), opro 0.642 ± 0.011, textgrad_compact_dedup 0.454 ± 0.219 (0.329, p 0.73),
    TPE 0.539 ± 0.174 (p 0.075), random_matched 0.442 ± 0.236 (p 0.008).
  - 29 px: opro_dedup 0.710 ± 0.038 (0.711), opro 0.704 ± 0.015, textgrad_compact_dedup 0.622 ± 0.078 (p 0.047),
    TPE 0.529 ± 0.100 (p 0.006), random_matched 0.522 ± 0.172 (p 0.006).
  - Paired by start (10 pairs, Wilcoxon): opro_dedup beats textgrad_compact_dedup 8/10 (p 0.007), TPE 9/10 (p 0.002),
    random_matched 10/10 (p 0.001).
- **The plain LLM proposer is robust to the start; the textual-gradient loop is not.** OPRO reaches 0.63–0.75 in all
  20 jobs. TextGrad fails at 96 px in 3/5 repeats (0.24–0.33): it oscillates across the detectability cliff with
  pixelation (and mixes up "N blocks across the face" with "N px blocks", whose strengths run in opposite directions),
  keeps the start's RetinaFace for all 10 evals in r3/r4, and never tries the gaussian 65–75 % band that every OPRO
  repeat finds. Run 13-b's TextGrad ≥ OPRO result came from the shared Haar start and does not survive random starts.
- **Claim change:** the supported claim is an LLM proposer with score history (agentic search loop) beating random
  search and TPE at equal budget; the TextGrad critique/gradient step is an ablation that hurts robustness.
  The "TextGrad beats random" stop rule is not triggered (an LLM variant clearly beats random), but further TextGrad
  tweaks are not the priority.
- No errors, no cap stops, no parser misreads. Cost $1.567 (textgrad_compact_dedup $1.334, $0.120–0.159/job; opro $0.109;
  opro_dedup $0.124, $0.011–0.015/job).
- Budget: $9.40 of $12.50 spent ($2.78 untracked + $6.62 tracked), $3.10 left.

## 2026-12-14-b — confirm the LLM proposer with 10 repeats per scale; add a Latin hypercube baseline
- Methods (10 evals, 10 repeats, both scales, 80 jobs, random starts `start_point(2100 + r)`, new baseline seeds via
  `seed_offset` 100): opro_dedup (the winner of 14-a, unchanged); random_matched and tpe (unchanged); **lhs** (new,
  `scripts/search_baselines.py`): a seeded Latin hypercube over the same five knobs, the space-filling, grid-like
  baseline the January venue condition asks for (at 10 evals a factorial grid cannot give most knobs more than one
  level). Scoring, data and budget unchanged; every baseline is in the plan anyway.
- textgrad_compact_dedup is not rerun: at ~$0.14/job, 20 more jobs would take most of the remaining budget, and 14-a
  already measured it under the identical protocol (5 repeats per scale). It stays in the paper as the ablation.
- Why: 14-a gives opro_dedup 5 repeats per scale; 10 independent starts per scale tests whether its 96 px edge over
  TPE (p 0.075 at n = 5) is real, and lhs closes the "grid search" baseline gap.
- Estimated cost: 20 opro_dedup × $0.0124 (mean in 14-a) = $0.25; upper bound 20 × $0.06 cap = $1.20.
  $9.40 + $1.20 = $10.60 ≤ $12.50.

## 2026-12-15 — results of 2026-12-14-b (`results/2026-12-14-b/analysis.md`, `analysis.png`)
- Best P×U, mean ± sd (median), 10 repeats from random starts; p = one-sided Mann–Whitney, opro_dedup greater:
  - 96 px: opro_dedup 0.622 ± 0.121 (0.662), TPE 0.505 ± 0.138 (p 0.044), random_matched 0.416 ± 0.199 (p 0.006),
    lhs 0.380 ± 0.155 (p 0.0008).
  - 29 px: opro_dedup 0.698 ± 0.038 (0.702), TPE 0.550 ± 0.053 (p 0.0001), random_matched 0.473 ± 0.226 (p 0.0007),
    lhs 0.453 ± 0.180 (p 0.0004).
  - Paired by start (20 pairs): beats TPE 17/20 (p 0.0003), random_matched 17/20 (p 0.0001), lhs 19/20 (p < 0.0001).
  - Pooled with 14-a (15 repeats per scale): vs TPE p 0.009 (96 px), p < 0.0001 (29 px).
- **Confirmed: the LLM proposer beats random, TPE and Latin hypercube at both face sizes.** LHS is the weakest baseline.
- One proposer failure (96 px r4, 0.280): locked into "N blocks across the face" pixelation from eval 1 and never
  tried gaussian; 1/30 proposer jobs over 14-a + 14-b.
- Proposer reaches P×U ≥ 0.6 in 19/20 jobs (median eval 2) vs 4–7/20 for the baselines; Haar 0/200 vs 58–78/200.
- 2/200 malformed LLM proposals (pixelate with a gaussian-style strength line), neither a job's best. No errors, no
  cap stops, no repeats.
- Cost $0.229 (opro_dedup $0.0107–0.0139/job). Budget: $9.63 of $12.50 spent ($2.78 untracked + $6.85 tracked), $2.87 left.

## 2026-12-15-a — does the proposer's lead survive a 20-evaluation budget?
- Methods (20 evals, 10 repeats, both scales, 80 jobs, random starts `start_point(2200 + r)`, new baseline seeds via
  `seed_offset` 200): opro_dedup, random_matched, tpe, lhs — all unchanged. Only the evaluation budget changes (10 → 20),
  so every baseline is rerun in this plan at the same budget.
- Why: 14-b confirmed the proposer at 10 evals; the obvious reviewer question is whether TPE (which has only 6
  model-based trials at 10 evals) or random search catches up with a larger budget. This is the paper's
  "budget sweep" TODO. textgrad_compact_dedup not rerun (cost, and already an ablation).
- `run_one.sh`: per-job cap for opro_dedup raised from $0.06 to $0.08 (the prompt carries twice the history), so a cap
  stop cannot truncate a 20-eval job. The cap only limits the LLM method; it does not favour it.
- Estimated cost: 20 opro_dedup jobs; ~$0.03/job expected (history doubles), upper bound 20 × $0.08 = $1.60.
  $9.63 + $1.60 = $11.23 ≤ $12.50. After this run roughly $1.3–2.3 will be left: enough for one small LLM batch at most.

## 2026-12-15 — results of 2026-12-15-a (`results/2026-12-15-a/analysis.md`, `analysis.png`)
- Best P×U after 20 evaluations, mean ± sd (median), 10 repeats from random starts; p = one-sided Mann–Whitney,
  opro_dedup greater:
  - 96 px: opro_dedup 0.584 ± 0.159 (0.656), **TPE 0.610 ± 0.077 (0.637, p 0.26)**, lhs 0.551 ± 0.185 (p 0.093),
    random_matched 0.514 ± 0.170 (p 0.070).
  - 29 px: opro_dedup 0.709 ± 0.037 (0.705), TPE 0.607 ± 0.069 (p 0.0007), random_matched 0.599 ± 0.132 (p 0.004),
    lhs 0.595 ± 0.108 (p 0.0007).
- **TPE catches the proposer at 96 px with 20 evaluations; the lead holds at 29 px.** At 10 evaluations the lead holds at
  both sizes when the 25 repeats of 14-a, 14-b and this run are pooled (vs TPE p 0.004 / < 0.0001), but this run's 10
  repeats alone give p 0.12 vs TPE at 96 px.
- **Claim change:** the supported claim is sample efficiency (good settings in ~5 evaluations), not better settings at
  any equal budget.
- Diagnosis: (1) lock-in: 2/10 repeats at 96 px spent all 20 evaluations in "N blocks across the face" pixelation
  (max 0.28) and never tried gaussian; over the three runs 3/25 searches at 96 px, 0/25 at 29 px. (2) Evaluations 11–20
  gain the proposer ≤ 0.005 in every job (TPE: +0.148 / +0.090 on average): it only refines by 1–2 px.
- 3/400 malformed proposals, none a job's best; 16 repeats got past the no-repeat rule. No errors, no cap stops.
- Cost $0.805 (opro_dedup $0.029–0.060/job, mean $0.040). Budget: $10.43 of $12.50 spent ($2.78 untracked + $7.65
  tracked), $2.07 left.

## 2026-12-15-b — can the proposer escape lock-in? plus a free held-out check
- 96 px only (where the proposer fails), 20 evaluations, 10 repeats, random starts `start_point(2300 + r)`, baseline seeds
  `seed_offset` 300. 70 jobs. Ten repeats instead of the usual two for a screen, because the failure being fixed occurs in
  ~1 of 8 searches and two repeats would not show it; even ten only give a first indication.
- LLM methods: opro_dedup (unchanged control, needed for pairing by start);
  **opro_explore** (stall rule: when the best P×U has not risen by 0.01 in the last 3 evaluations, the next proposal must
  use a blur form not used in those 3; the prompt gives the count and best score per form; at most one forced exploration
  per 3 evaluations; counts against the same 20 evaluations);
  **opro_tpe** (the LLM proposes 5 configurations, then TPE, seeded with all of them, spends the other 15).
- Free baselines: random_matched, tpe (unchanged; the refactored `run_tpe` proposes identical points to the old code for
  the same seeds), and **tpe_nohaar** (Haar removed from the space: how much of the LLM's lead is only knowing Haar is bad).
- **heldout** (free, `scripts/eval_heldout.py`): re-scores the best configuration of every search in 14-b and 15-a, both
  face sizes, on ~200 WIDER FACE images outside the tuning sample and the next 100 LFW identities. Answers the paper's
  "are the settings overfit to the 40-image / 100-identity verifier" TODO. LFW is downloaded in the job
  (`scripts/fetch_heldout.sh`). Not a search, so `summary.md` skips it.
- Decision rule, set before the run: a variant is worth confirming if its mean best P×U is above opro_dedup and TPE and no
  repeat ends below 0.5. If neither qualifies, stop changing the proposer and write the claim as sample efficiency.
- Estimated cost: 10 opro_dedup × $0.040 + 10 opro_explore × $0.08 (cap) + 10 opro_tpe × $0.03 (cap) = $1.50 (realistic
  ~$0.9); with every job at its cap $1.90. $10.43 + $1.90 = $12.33 ≤ $12.50.

## 2026-12-16 — results of 2026-12-15-b (`results/2026-12-15-b/analysis.md`, `analysis.png`)
- Best P×U at 96 px after 20 evaluations, mean ± sd (worst), 10 repeats: **opro_explore 0.662 ± 0.017 (0.639)**, tpe_nohaar
  0.631 ± 0.055 (0.515), opro_dedup 0.624 ± 0.123 (0.278), opro_tpe 0.620 ± 0.138 (0.229), TPE 0.516 ± 0.172 (0.148),
  random_matched 0.496 ± 0.199 (0.107).
- **The stall rule meets the pre-set decision rule**: beats TPE (p 0.002) and random (p 0.006), no failed search; both locked-in
  searches recovered. It fixes the worst case, not the median, and is not significantly better than opro_dedup (p 0.40).
- **TPE without Haar ties the proposers at 20 evaluations** (p 0.15 / 0.29) but not at 10 (0.494 vs 0.624, p 0.001). The claim
  stays sample efficiency.
- Pooled 15-a + 15-b (20 repeats, 96 px, 20 evals): opro_dedup 0.604 vs TPE 0.563, p 0.013 unpaired, 0.072 paired. Unsettled.
- **Held-out check: tuned settings transfer** (160 searches, mean change −0.007, Spearman 0.97, method order unchanged). But the
  14-b lead over TPE at 96 px / 10 evals drops to p 0.081 on held-out data (tuning p 0.044); 29 px leads hold (p ≤ 0.003).
- Cost $0.740. Budget: $11.17 of $12.50 spent ($2.78 untracked + $8.39 tracked), $1.33 left.

## 2026-12-16-a — confirm the stall rule at both face sizes; attackers that know the settings (free)
- 20 evaluations, 10 repeats, both scales, new starts `start_point(2400 + r)`, baseline seeds `seed_offset` 400. 120 jobs.
- LLM: **opro_explore** only, unchanged. opro_dedup is not rerun: both together would cost about $1.47, more than is left.
  Comparisons with opro_dedup are therefore across runs (20 repeats at 96 px, 10 at 29 px, different starts).
- Free baselines, all rerun: random_matched, tpe, tpe_nohaar (first time at 29 px), lhs.
- **attackers** (free, `scripts/eval_attackers.py`): the threat model lets the adversary know the anonymizer's settings, but the
  attacker used so far ignores them and matches anonymized probes against clear gallery photos. This scores a matched-gallery
  attacker (same blur applied to its own gallery photos) and the clear-landmark oracle, on the audit settings and on
  the best configuration of every search in 14-b, 15-a and 15-b. Search scoring is unchanged. **If the matched attacker breaks the
  converged settings (gaussian ~70 px), their privacy scores are too optimistic, and the objective has to use
  the stronger attacker with every method rerun.** That would change the paper's main table, so it is tested before more writing.
- Confirmation rule, set before the run: confirmed if opro_explore beats random_matched and tpe at both face sizes (one-sided
  Mann–Whitney p < 0.05) and no search ends below 0.5. The comparison with tpe_nohaar is reported either way.
- Estimated cost: 20 × $0.033 = $0.67. Per-job cap lowered to $0.065 (highest job so far: $0.042 with this method, $0.060 with
  opro_dedup), so at most about $1.30. $11.17 + $1.30 = $12.47 ≤ $12.50. After this run no useful LLM batch fits.

## 2026-12-16 — results of 2026-12-16-a (`results/2026-12-16-a/analysis.md`, `analysis.png`, `attackers.png`)
- Best P×U after 20 evaluations, mean ± sd (worst), 10 repeats:
  - 96 px: opro_explore 0.656 ± 0.019 (0.638), tpe_nohaar 0.619 ± 0.125 (0.267), lhs 0.604 ± 0.073, TPE 0.589 ± 0.172 (0.223),
    random_matched 0.578 ± 0.106 (p 0.005).
  - 29 px: opro_explore 0.710 ± 0.026 (0.662), TPE 0.690 ± 0.014 (p 0.038), tpe_nohaar 0.662 ± 0.059 (p 0.007), lhs 0.631 ± 0.095,
    random_matched 0.583 ± 0.122 (p 0.001).
- **The stall rule fails the pre-set confirmation rule**: no significant lead over TPE at 96 px (p 0.60; TPE's median is higher,
  0.665 vs 0.653). It beats random at both sizes and never ended below 0.638 in 30 searches. No lock-in occurred at 96 px, so the
  rescue was not tested again. The claim stays sample efficiency (near-final after 5 evaluations) and few failures.
- **Knowing the settings does not break them**: a gallery blurred the same way raises re-ID on good 96 px settings from 18.7 to
  22.5 % and costs 0.02 P×U on average. The objective and the main table stand for this attacker.
- **But tuned settings leave 19 % (96 px) and 13 % (29 px) of blurred faces identifiable**, chance 1 %. Now stated in the paper.
  Strong gaussian blur that looked like chance is not (101 px kernel: 3.8 -> 8.8 %).
- Checked: the LLM's fractional strengths, which the baselines cannot draw, do not explain its lead (≤ 0.002 P×U).
- Cost $0.678. Budget: $11.85 of $12.50 spent ($2.78 untracked + $9.07 tracked), $0.65 left.

## 2026-12-16-b — free: attacker trained on anonymized faces; baselines at 100 evaluations
- **No LLM jobs**: $0.65 is below one 10-repeat, two-size proposer batch ($0.68 expected, $1.30 at its caps).
- **trained_attacker** (`scripts/eval_trained_attacker.py`): for every setting, a linear head (ridge or LDA) on frozen ArcFace embeddings,
  fitted on anonymized photos of ~1,480 other LFW people. Head and hyper-parameters are chosen on 200 validation people; the 100
  test people and the 100 held-out people are excluded from training. Scores the 18 audit settings and the best configuration of every
  search of 16-a, both sizes. This is the attacker Hanisch et al. ask for, short of fine-tuning the backbone.
- **Rule, set before the run:** if the trained attacker lowers the mean P×U of 16-a's proposer configurations by more than 0.10 at either
  size, or the proposer no longer beats random_matched at 20 evaluations under it (p < 0.05), the search objective has to use
  the trained attacker and every search has to be rerun. That needs a top-up, because the LLM searches would be rerun too.
- **random_matched, tpe, tpe_nohaar at 100 evaluations**, 10 repeats, both sizes, new starts `start_point(2500 + r)`, `seed_offset` 500: how
  many evaluations a free method needs to reach what the proposer has after 5 and 20, and an estimate of the best reachable P×U
  (the regret TODO in the paper). All searches in this plan have the same budget. The proposer is compared across runs, from different
  starts, and that comparison will be labelled as such.
- 80 jobs, about 1–1.6 h each, no API cost.

## 2026-12-17 — results of 2026-12-16-b (`results/2026-12-16-b/analysis.md`)
- **The trained attacker meets the pre-set rule: the objective has to change.** It lowers the proposer's mean P×U at 96 px from 0.656 to
  0.519 (drop 0.137, rule 0.10); at 29 px 0.710 -> 0.665. On searches that ended above 0.6 it names 35.3 % (96 px) and 26.5 % (29 px) of
  the blurred faces, against 18.0 and 15.0 % for the search's own attacker. Every search has to be rerun against it; the LLM part
  needs budget.
- **Correction:** "18.7 -> 22.5 %, costs 0.02 P×U" is run 2026-12-16-a's matched-gallery attacker, not the trained one.
- The comparison between methods survives: under the trained attacker the proposer beats random at both sizes (p 0.004, 0.0001) and TPE at
  29 px (p 0.001), and ties TPE at 96 px (p 0.48).
- 100 free evaluations: TPE reaches 0.687 / 0.726, tpe_nohaar 0.693 / 0.709, random 0.654 / 0.672. At 96 px that is above the
  proposer's 20-evaluation result. TPE needs 54 / 48 evaluations to match the proposer's mean after 5.
- No API cost. Budget unchanged: $11.85 of $12.50 spent.

## 2026-12-17-a — free: all LFW people, three recognizers, trained-attacker objective, full WIDER FACE recall
Pre-registered before the run. No LLM jobs (budget paused).
- **scaled** (`scripts/eval_scaled.py`): the 18 audit settings and the best configuration of every 16-a search, both face sizes, on every
  LFW person with two or more photos (about 1,680, two photos each, gallery and probe swapped), with ArcFace ResNet-50, FaceNet
  Inception-ResNet-v1 (VGGFace2) and SFace MobileFaceNet. Attackers per recognizer: clear gallery, matched gallery, LDA head trained on
  the other half of the people (hyper-parameters fixed to the pair 16-b's validation chose most often).
  - Primary: opro_explore against tpe and against random_matched, best-of-20 P×U, one-sided Mann–Whitney at 5 %, per face size, ArcFace with
    clear gallery. A lead found on 100 people is kept in the paper only if it holds here. Expected from 16-a: lead at 29 px against both, at 96 px
    against random only.
  - Secondary, reported whatever they show: the same tests per recognizer and attacker; mean re-ID of the tuned settings per recognizer with
    95 % bootstrap intervals over people; rank correlation of P×U between 100 and all people.
  - Re-ID falls when the gallery grows, so accuracy at 1,680 people is not compared with accuracy at 100 as if it were progress in privacy.
- **random_matched_trained, tpe_trained, tpe_nohaar_trained** (`--attacker trained`): the free searches again, scored by the better of the plain
  attacker and an LDA head trained per evaluation on 500 other people. 20 evaluations, 10 repeats, both sizes, starts
  `start_point(2600 + r)`, `seed_offset` 600. These are the baselines `opro_explore_trained` will be compared with, **same starts**, when the
  budget allows: one-sided Mann–Whitney at 10 and 20 evaluations, both sizes; confirmed only if it beats random and TPE at both sizes.
- **recall_full**: detector recall against threshold on every usable WIDER FACE val image instead of 30. Reported next to the old numbers;
  if the recall of a detector differs by more than 0.05 at the proposer's thresholds, P is recomputed with the full-set recall.
- **chokepoint_probe**: archive layout and YuNet detection rate for ChokePoint (surveillance video, CC BY-NC 4.0, no registration), the
  candidate second dataset. Not a result. YouTube Faces needs a personal registration form; CelebA's identity labels are released on request
  only. Neither is used.
- 120 jobs, 16 to 17 of each 20 probe/recall jobs are empty. Expected at most 2.5 h per job. No API cost.

## 2026-12-17-b — `scaled` again after a setup failure (free)
- All `scaled` jobs of 2026-12-17-a stopped within two minutes, before scoring anything. Their logs are committed only when that run ends;
  the likely cause is the SFace download, the one new URL that had never been used on the runner. Now every recognizer is fetched on its own with a
  second source, a missing one is recorded instead of ending the job, and a failing job prints the end of its log.
- Same method, settings and pre-registered tests as in 2026-12-17-a. If a recognizer is missing, its secondary tests are reported as not run.
- The other 2026-12-17-a jobs (trained-attacker searches, recall, ChokePoint probe) continue on branch run/2026-12-17-a. **The next run branch has
  to merge both.**

## 2026-12-17 — results of 2026-12-17-a and 2026-12-17-b (`results/2026-12-17-b/analysis.md`)
- **The pre-registered primary test fails.** On all 1,680 LFW people none of the proposer's 20-evaluation leads hold: 96 px against random p 0.15, 29 px against random
  p 0.71, 29 px against TPE p 0.998, where TPE is ahead (0.757 against 0.718, two-sided p 0.006). By the rule set before the run these leads leave the paper's claims.
- Under the trained attacker the proposer still beats random at both sizes (p 0.032, 0.0014) but not TPE (p 0.52, 0.11).
- The scores of 100 and 1,680 people rank the settings differently (rank correlation 0.70 and 0.31): the search objective needs a larger gallery.
- Survives: few bad searches at 96 px; trained attacker much stronger than the clear gallery (6.1 -> 22.4 %, 5.1 -> 15.3 %); pixelation safer than gaussian at 29 px, with both recognizers.
- Recall on 1,858 images agrees with the 30-image sample within 0.029 at the proposer's thresholds.
- FaceNet did not load. The free trained-attacker baselines of 17-a do not differ from each other.
- No API cost. Budget unchanged: $11.85 of $12.50 spent.

## 2026-12-17-c — free: the 10-evaluation claim on all LFW people, FaceNet, surveillance video
Pre-registered before the run. No LLM jobs.
- **scaled_short**: best of the first 10 evaluations (25 repeats: 14-a, 14-b, 15-a) and of 20 (10 repeats: 15-a) of opro_dedup, tpe and random_matched, on all 1,680 people,
  three recognizers, same attackers as `scaled`.
  - Primary: opro_dedup against tpe and against random_matched at 10 evaluations, ArcFace with clear gallery, one-sided Mann–Whitney at 5 %, per face size. The 10-evaluation claim
    stays in the abstract only where it holds here. The same tests with the trained attacker are reported next to it whatever they show.
  - Secondary: 20 evaluations, FaceNet, SFace, full WIDER recall, worst search.
- **scaled_facenet**: the FaceNet half of 2026-12-17-b that did not run. Weights are now pinned by hash. Same tests.
- **chokepoint** (`scripts/eval_chokepoint.py`): 25 people on real surveillance video, 3 frames of each of 300 tracks; gallery is one still per person plus LFW people as distractors;
  native size (about 70 px) and 29 px; the settings of `scaled`.
  - Primary: rank correlation over settings between trained-attacker re-ID (ArcFace, frames) on LFW (`scaled`) and on ChokePoint, per face size. The audit is said to carry over if it is at least 0.8.
  - Secondary: re-ID of the tuned settings with a bootstrap interval over the 25 people; trained against clear gallery; linking the 3 frames of a track against single frames; clear-face rate.
  - Only 25 people: differences between searchers are not tested on it.
- 60 jobs, expected at most 2 h each.

## 2026-12-18 — results of 2026-12-17-c (`results/2026-12-17-c/analysis.md`)
- **Primary test passes.** On all 1,680 LFW people, best of 10 evaluations, ArcFace with clear gallery, 25 repeats: 96 px opro_dedup 0.690 against tpe 0.571 (p 0.0001)
  and random_matched 0.479 (p 0.0012); 29 px 0.724 against 0.602 (p 0.0005) and 0.566 (p 0.035). The 10-evaluation claim may stay, worded for 1,680 people.
- Trained attacker, same comparison: all four p below 0.0001. Weaker with other recognizers: FaceNet against TPE p 0.17 (96 px) and 0.053 (29 px), SFace 0.13 and 0.053
  with the clear gallery (trained gallery: SFace p 0.004 and 0.0003, FaceNet 0.14 and 0.035).
- At 20 evaluations (10 repeats) the proposer ties TPE and random with the clear gallery, as in 17-b.
- FaceNet half of 17-b: no 20-evaluation lead at 96 px (p 0.14 to 0.26); at 29 px TPE is ahead (0.794 against 0.736).
- **ChokePoint carry-over rule fails at native size**: rank correlation of trained re-ID LFW vs ChokePoint 0.589 (rule 0.8); holds at 29 px (0.846).
  Detection collapses on ChokePoint: the tuned settings keep 1.7 % (native, 66 px faces) and 3.0 % (29 px) of faces detectable, against 81 % and 83 % on LFW.
  Relative gaussian 50 % keeps 98.9 % of LFW faces and 26.9 % of ChokePoint faces, so face size alone does not explain it. Possible artefacts not yet ruled out
  (crop and padding of the 66 px video faces, colour, motion blur): `chokepoint_check`, next free run.
- No API cost. Budget unchanged: $11.85 of $12.50 spent.

## 2026-12-18-a — free: no-search and seeded baselines at 10 evaluations (mock review 1, M3)
Pre-registered before the run. No LLM jobs.
- New methods in `scripts/search_baselines.py`, objective unchanged (100 tuning people, ArcFace, clear gallery):
  - **sweep**: RetinaFace at its library default 0.5, padding 15, 5 evenly spaced strengths each of relative gaussian (10..150 %) and relative pixelation (2..16 blocks).
  - **bisect**: same detector, coarse-to-fine on strength, 5 evaluations per relative family.
  - **tpe_seeded**: TPE whose first 3 evaluations are fixed practitioner defaults (`DEFAULTS`, written before the run, not taken from LLM output), then 7 TPE steps.
- 10 evaluations, 25 repeats with the starts of 14-a, 14-b and 15-a (plan key `start_seeds`), so every repeat pairs with an opro_dedup search on the same start. Both sizes. 150 jobs, about 10 min each.
- **Primary (run 2026-12-18-b, rescoring on all 1,680 LFW people with `eval_scaled.py`)**: opro_dedup against each of sweep, bisect and tpe_seeded at 10 evaluations,
  ArcFace with clear gallery, one-sided Mann–Whitney at 5 % per size. Rule: if any of the three is not beaten at a size, the searcher is no longer a main contribution
  at that size and moves to one subsection. Trained attacker and the 100-person scores of this run are reported next to it whatever they show.

## 2026-12-18-b — free: the registered M3 test on all LFW people; ChokePoint crop-format check (mock review 1, M1)
Pre-registered before the run (analysis code `scripts/analyze_18b.py` committed with this entry). No LLM jobs.
- **scaled_base10** (`eval_scaled.py --budgets 10 --methods sweep bisect tpe_seeded`): best of 10 of every 18-a search, rescored on all 1,680 LFW people,
  ArcFace, FaceNet, SFace, same attackers as `scaled`. opro_dedup's best of 10 on the same 25 starts is taken from 17-c (`scaled_short`); scoring is per
  setting and deterministic, which the analysis checks on the clear-face row both runs score.
  - **Primary** (as registered in 18-a): opro_dedup against each of sweep, bisect, tpe_seeded, ArcFace with clear gallery, one-sided Mann–Whitney at 5 %
    per size. If any of the three is not beaten at a size, the searcher is no longer a main contribution at that size and moves to one subsection.
  - Reported whatever they show: trained attacker, FaceNet, SFace, paired wins over the 25 starts, means next to medians (on 100 people the
    proposer's 96 px mean was below all three baselines although the test passed).
- **chokepoint_check** (`scripts/chokepoint_check.py`, detection only): the 17-c collapse (tuned settings keep 1.7 % / 3.0 % of ChokePoint faces detectable)
  may come from the crop format: ChokePoint probes are tight 96x96 crops, LFW photos have context around the face. Every setting of `chokepoint`
  (audit grid + best of 2026-12-16-a) is re-detected on ChokePoint crops with replicated and with constant borders, on LFW photos at the probes'
  face width (`lfw_full`), and on the same LFW photos cut to ChokePoint's crop format (`lfw_tight`). Sharpness (Laplacian variance) of clear faces too.
  - **Primary**, per size: mean detection of the tuned settings on `lfw_tight` below 0.20 (with `lfw_full` above 0.50) -> the collapse is put down to
    the crop format and 4.7 says the video result does not show a property of video; 0.50 or more -> it is a property of the video faces;
    otherwise inconclusive. Sanity: `cp_replicate` within 0.02 of 17-c's ChokePoint detection rate per setting.
- `eval_scaled.py` now writes a complete, empty result when a part has no setting (18-b has 5 to 6 settings in 10 parts).
- 40 jobs, expected under 1 h each.

## 2026-12-19 — results of 2026-12-18-b (`scripts/analyze_18b.py`, run on results of 14-a, 14-b, 15-a, 17-c, 18-a, 18-b)
- Sanity holds: the clear-face row is identical in 17-c and 18-b at both sizes; `cp_replicate` matches 17-c's ChokePoint detection exactly (max difference 0.000).
- **Registered M3 test fails at both sizes.** All 1,680 LFW people, best of 10, ArcFace with clear gallery, one-sided Mann–Whitney:
  - 96 px: opro_dedup 0.690 (median 0.734) beats sweep and bisect (both 0.675, p < 0.0001; ahead on 22 of 25 paired starts) but **not tpe_seeded 0.763 (p 1.00; proposer ahead on 2 of 25)**.
  - 29 px: opro_dedup 0.724 does **not** beat sweep or bisect (0.717, p 0.068) nor tpe_seeded 0.782 (p 1.00; ahead on 0 of 25).
  - By the rule registered in 18-a, the searcher is no longer a main contribution at either size and moves to one subsection.
- Why tpe_seeded wins: its best of 10 is its **first fixed default** (RetinaFace 0.5, padding 15, relative gaussian 70 %) in 22 of 25 searches at 96 px and 24 of 25 at 29 px.
  The defaults were written on 2026-12-18 before any run that scored them, but after earlier results had been seen, so they are not free of hindsight; say so wherever they appear.
- Reported whatever they show: trained attacker 96 px opro_dedup 0.577 vs tpe_seeded 0.610 (p 0.98), sweep/bisect 0.577; **29 px trained: opro_dedup 0.678 beats tpe_seeded 0.633 (p 0.0001) and sweep/bisect 0.618 (p < 0.0001)**.
  FaceNet and SFace: proposer beats sweep/bisect at both sizes (p <= 0.0015) and loses to tpe_seeded everywhere except SFace trained at 29 px (0.730 vs 0.743, p 0.95).
- **chokepoint_check: inconclusive at both sizes under the registered rule.** Tuned settings, mean detection: 96 px (66 px faces) cp_replicate 0.017, cp_constant 0.009, lfw_full 0.235, lfw_tight 0.143;
  29 px cp 0.030 / 0.004, lfw_full 0.415, lfw_tight 0.305. The rule needed lfw_full above 0.50 for a crop-format verdict. Exploratory: LFW faces shrunk to ChokePoint's face width already lose most
  detections (0.235 at 66 px), tight cropping costs a further third, and ChokePoint frames are about half as sharp (Laplacian median 105 vs 235), so size, crop and sharpness all contribute.
- No API cost.

## 2026-12-19-a — free: small-face recall (mock review 1, S1)
Pre-registered before the run. No LLM jobs.
- **recall_small** (`eval_recall_full.py --min-px 20 --max-px 40`): recall of YuNet, RetinaFace and Haar on WIDER FACE val faces whose sides are 20 to 39 px after scaling to 640 px,
  over the same threshold grid as `recall_full`. Every val image with a face of at least 20 raw pixels is listed. One detector per repeat, scale 1 only.
- **Use**: recompute the 29 px privacy-utility score of every setting in `scaled_short` (17-c) and `scaled_base10` (18-b) with this recall in place of the >= 40 px recall, and repeat the
  18-b primary comparison at 29 px. Reported in 4.6 next to the registered result whatever it shows; it does not replace the registered 18-b outcome.
- 3 jobs (plus skipped cells), expected under 1 h each.

## 2026-12-19 — results of 2026-12-19-a (`scripts/analyze_19a.py`, run on results of 17-a, 17-c, 18-b, 19-a)
- Recall on WIDER FACE val faces of 20-39 px (4,420 faces) against faces of at least 40 px (3,263 faces, 17-a): YuNet 0.841 vs 0.921 at 0.5,
  RetinaFace 0.909 vs 0.961 at 0.5, Haar 0.160 vs 0.513. The replay shortcut matches a direct run (YuNet 0.709, RetinaFace 0.836 at 0.6).
- **Registered use (29 px, all 1,680 LFW people, best of 10, ArcFace, clear gallery), with the 20-39 px recall in place of the search's recall:**
  opro_dedup 0.668 does not beat sweep or bisect (0.700, p 0.9997) nor tpe_seeded (0.764, p 1.00). The registered 18-b outcome stands
  (it already failed at 29 px); with small-face recall the proposer is now behind every baseline at 29 px, not tied.
- Why: 20 of the proposer's 25 best settings use YuNet, which loses more recall on small faces (mean recall of the chosen detector/threshold
  0.917 -> 0.847) than RetinaFace, which all baseline winners use (0.931 -> 0.909).
- Reported whatever it shows: **trained attacker at 29 px**, the one cell where the proposer still won: with small-face recall it beats
  sweep/bisect (0.626 vs 0.603, p 0.003) but **no longer tpe_seeded (0.618, p 0.11)**. FaceNet and SFace: proposer behind or not ahead everywhere.
  With the >= 40 px full-WIDER recall (17-a) instead, ArcFace clear: 0.730 vs sweep/bisect 0.739 (p 0.69), tpe_seeded 0.807.
- No API cost.

## 2026-12-19-b — free: person-level utility (mock review 1, M4)
Pre-registered before the run (analysis code `scripts/analyze_19b.py` committed with this entry). No LLM jobs.
- **person_utility** (`scripts/eval_person_utility.py`): 400 WIDER FACE val images (recall listing, seed 42, longer side 640 px). Every annotated face
  of at least 8 px is anonymized with the setting (ground-truth boxes, so detector misses do not enter: worst case for utility). Person detectors:
  YOLOX-S (COCO, OpenCV model zoo ONNX, person score >= 0.5, NMS 0.45) if its model downloads on the runner, and OpenCV's HOG pedestrian detector always.
  Agreement = share of clear-image person boxes found again (IoU >= 0.5, one-to-one) on the anonymized image; also the count ratio.
- Settings: audit grid, best configuration of every search in 16-a and 18-a at both face scales, and the three practitioner defaults of 18-a (103 settings, 10 parts).
- **Primary**: mean agreement of the primary detector (YOLOX-S; HOG if YOLOX is missing or fails its self-check) over the tuned settings and,
  separately, over the three defaults. >= 0.95 -> the paper may say person detection is essentially unchanged; < 0.90 -> the paper reports a
  person-level utility cost; otherwise the number is reported without a qualitative claim. Self-check: YOLOX used only if >= 50 % of its
  clear-image person boxes contain an annotated face centre. Sanity: clear row agreement 1.0.
- ChokePoint full frames are not used: the archive we fetch (P1E) holds face crops only.
- 10 jobs, expected under 1 h each.

## 2026-12-20 — results of 2026-12-19-b (`scripts/analyze_19b.py`, run on results of 19-b)
- All 10 jobs complete, no errors. YOLOX-S downloaded and passed its self-check (86.8 % of its 1,265 clear-image person boxes contain an annotated face centre), so it is the primary detector.
  366 of the 400 listed images loaded, 1,933 faces anonymized; HOG finds 290 reference persons. Sanity holds: clear row agreement 1.000 for both detectors.
- **Registered outcome: person-level utility cost.** YOLOX agreement with clear-image person boxes (IoU >= 0.5): tuned settings (83) mean **0.663** (min 0.496), count ratio 0.695;
  the three practitioner defaults mean **0.647** (min 0.602); audit grid (17) 0.606. Both below the registered 0.90 -> the paper reports a person-level utility cost.
- Reported whatever it shows: HOG agreement 0.739 (tuned) / 0.739 (defaults), but its count ratio is about 1.10 (anonymization adds HOG false positives). The weakest audit setting,
  gaussian 30 % of face width, keeps 0.892 (YOLOX); the default gaussian 70 % keeps 0.725; pixelation with 8 blocks 0.613; solid mask 0.591.
- Caveat for the paper: ground-truth face boxes (every face >= 8 px) are anonymized, so faces a real detector would miss are anonymized too (worst case), and agreement at IoU 0.5 is stricter than AP.
  Prior work (Yang et al., ICML 2022) found person AP on VOC unchanged under face blurring; the difference in protocol must be stated.
- No API cost.

## 2026-12-20-a — free: where the person-detection loss comes from (review M4 follow-up); S3 capped view
Pre-registered before the run (analysis code `scripts/analyze_20a.py` committed with this entry). No LLM jobs.
- **person_utility_bins** (`eval_person_utility.py --breakdown`): same images, settings and detectors as 19-b. In addition, every clear-image person box is binned by the widest
  anonymized face whose centre lies inside it (none, < 16 px, 16-39 px, >= 40 px), and agreement is computed per bin and at IoU 0.3.
  - **Primary** (YOLOX, tuned settings, mean over settings): agreement in "none" >= 0.95 and in ">= 40 px" < 0.80 -> the loss is local to people whose face is anonymized and grows with face size;
    "none" < 0.90 -> the loss is not local; otherwise reported without a qualitative claim. Reported whatever they show: IoU 0.3, HOG, defaults.
  - Sanity: overall agreement per setting equal to 19-b.
  - 10 jobs, expected under 1 h each.
- **S3 capped view** (block 2 of `analyze_20a.py`, existing files of 17-c and 18-b, descriptive, no test): per method, share of best-of-10 settings whose end-to-end ArcFace re-identification
  (plain and trained) is at most 5 / 10 / 20 %, and their mean U. Note: the block was smoke-tested on the committed files (its first output line seen) a few minutes before this entry was committed;
  it carries no decision rule, so nothing depends on that.

## 2026-12-20 — results of 2026-12-20-a (`scripts/analyze_20a.py`, run on results of 17-c, 18-b, 19-b, 20-a)
- All 10 jobs complete, no errors. Sanity holds: overall agreement of every setting equals 19-b (max difference 0.0000, YOLOX and HOG).
- YOLOX reference person boxes by the widest anonymized face inside them: none 167, < 16 px 90, 16-39 px 579, >= 40 px 429.
- **Registered outcome: the loss is not local.** YOLOX, tuned settings (83), mean agreement: none **0.885** (< 0.90), < 16 px 0.652, 16-39 px 0.620, >= 40 px 0.638; IoU 0.3 overall 0.675.
  People whose face is anonymized lose about a third of their boxes whatever the face size; people with no anonymized face in their box still lose about a ninth.
- Reported whatever it shows: defaults none 0.872, < 16 px 0.711, 16-39 px 0.611, >= 40 px 0.594. **HOG is local and grows with face size**: tuned none 0.901, 0.658, 0.518, 0.331 (few HOG boxes have small faces: 14, 75, 26 in the face bins).
  IoU 0.3 changes little (YOLOX 0.663 -> 0.675), so the lost boxes are missing, not shifted.
- S3 capped view (block 2, descriptive, existing files of 17-c and 18-b, best of 10, 1,680 people, ArcFace, missed faces counted as clear), trained attacker:
  96 px no method's best at or below 20 % (means: proposer 29.2 %, sweep/bisect 22.5 %, seeded TPE 31.5 %); 29 px proposer 20/25 at or below 20 % (U 0.810), sweep/bisect 0/25 (20.9 %), seeded TPE 0/25 (28.0 %).
  Plain attacker: no best setting at 5 %; at 10 % sweep/bisect 25/25 at both sizes, proposer 0/25 and 5/25, seeded TPE 0/25 and 1/25.
- No API cost.

## 2026-12-20-b — free: split-half tuning on ChokePoint (mock review 1, M1)
Pre-registered before the run (analysis code `scripts/analyze_20b.py` committed with this entry; smoke-tested only on 17-c files with made-up detection flags). No LLM jobs.
- **chokepoint_split** (`eval_chokepoint.py --extra 60 --extra-seed 2020 --recognizers arcface`): ChokePoint P1E as in 17-c (3 frames per track, stills as gallery, 1,680 LFW
  distractors), both sizes. Candidates: audit grid, the best configurations of 16-a and 18-a, and 60 random anonymization settings from `search_space.sample` (detector part ignored:
  probes are found by the fixed YuNet). New: per-probe re-detection flags. 20 parts per size, 40 jobs, expected under 1 h each.
- **Score** on a set of portal people: P = 1 - (e - chance)/(clear - chance) with e the trained attacker's frame accuracy (ArcFace) and recall 1, U = re-detection rate, score P x U.
- **Primary** (200 random half splits of the 25 people, seed 0): choose the best candidate on half A, score it on half B ("CP-tuned"); compare with the mean half-B score of the LFW-tuned
  best configurations (16-a and 18-a searches). CP-tuned above in >= 95 % of splits and by >= 0.10 on average -> "tuning on the camera's own footage transfers to unseen people on that camera
  and beats tuning on LFW"; above in < 50 % -> "camera-specific tuning does not help"; otherwise no qualitative claim.
- Reported whatever they show: the same against the default gaussian_r70_p15; half-B trained re-ID (frames and tracks) and re-detection of the CP-tuned choice (its residual risk);
  optimism (half A minus half B); how often each candidate is chosen. Sanity: clear re-detection 1.0; shared settings equal 17-c's trained re-ID within 0.005.
- Expected beforehand (written now so it cannot be fitted later): the LFW-tuned settings re-detect almost nothing on ChokePoint (17-c), so the primary will likely pass; the informative numbers
  are the gap to the default and the re-ID the camera-tuned choice leaves.

## 2026-12-21 — results of 2026-12-20-b (`scripts/analyze_20b.py`, run on results of 17-c and 20-b)
- All 40 jobs complete, no errors. Sanity holds: clear re-detection 1.000, clear trained re-ID 0.999; trained re-ID of the settings shared with 17-c identical (max difference 0.0000; 66 settings at native size, 58 at 29 px).
- Native size (66 px median; 129 candidates, 25 people, 872 probes) and 29 px (121 candidates, 757 probes), chance 0.0012.
- **Registered outcome at both sizes: tuning on the camera's own footage transfers to unseen people on that camera and beats tuning on LFW.**
  Half-B P x U of the setting chosen on half A: native 0.185 (half A 0.202, optimism 0.016), 29 px 0.214 (0.239, 0.025); LFW-tuned settings 0.019 and 0.022;
  CP-tuned above in 100 % of 200 splits, mean gap +0.167 and +0.191 (rule: >= 95 % and >= 0.10).
- Reported whatever it shows: against the default gaussian_r70_p15 (half B 0.041 and 0.035) CP-tuned is above in 100 % of splits, gap +0.144 and +0.179.
- **Residual risk of the camera-tuned choice on half B: trained re-ID 48.5 % of frames (59.1 % of tracks), re-detection 39.1 % at native size; 57.4 % (70.2 %) and 50.8 % at 29 px.**
  The best ChokePoint score is reached by keeping faces detectable, and that keeps about half of them identifiable. Chosen most often: gaussian_a31_p15 (144/200) native; pixelate_r12_p15 (68), gaussian_r35_p14 (60), gaussian_r33_p29 (53) at 29 px.
- No API cost.

## 2026-12-21-a — free: re-ID cap inside the objective (mock review 1, S3)
Pre-registered before the run (code: `--objective capped` in `scripts/search_baselines.py`, unit tests `tests/unit/test_capped_objective.py`; analysis `scripts/analyze_21a.py`,
smoke-tested only on copies of 17-a files under the new method names, output not read). No LLM jobs.
- Why: S3 (20 Dec) and 20-b show that P x U rewards keeping faces detectable and leaves 15-60 % identifiable; an operator would rather fix a re-ID ceiling and keep as much utility as possible.
- **tpe_seeded_capped_trained** and **bisect_capped_trained**: the 18-a searches (seeded TPE with the three practitioner defaults; bisection with RetinaFace 0.5 / 15 px), but each evaluation
  scores utility if its search-time end-to-end re-ID (trained attacker as in 17-a: the better of plain and trained, 100-person tuning gallery) is at most **0.10**, else -(re-ID - 0.10).
  20 evaluations, 10 repeats, both sizes, start seeds 2600 + r and TPE seeds 600 + r (the same as 17-a's tpe_trained and random_matched_trained, which serve as the P x U comparison). 40 jobs, about 50 min each.
- **Capped utility** of a search = highest utility among its 20 evaluations with search-time re-ID <= 0.10; 0 if none (infeasible).
- **Primary** (per size): capped tpe_seeded against 17-a tpe_trained (P x U objective, cap applied afterwards), 10 pairs by repeat, one-sided Wilcoxon signed-rank;
  p < 0.05 -> "putting the cap in the objective finds more utility under the cap than selecting afterwards from a P x U search" at that size; otherwise no such claim.
- Reported whatever they show: feasible searches per method, mean capped utility of all four methods (incl. bisect and 17-a random_matched_trained), the same at cap 0.20, P x U of the capped winners.
- Follow-up (not part of this rule): re-score the capped winners on all 1,680 LFW people in a later free run, since the cap is checked on the 100-person tuning gallery here.

## 2026-12-21 — results of 2026-12-21-a (`scripts/analyze_21a.py`, run on results of 17-a and 21-a)
- All 40 jobs complete, no errors.
- **Registered outcome at both sizes: no claim.** Utility under a search-time end-to-end re-ID cap of 0.10: capped seeded TPE 0.002 against 0.000 for the P x U search
  with the cap applied afterwards (96 px, one-sided Wilcoxon p 0.078), and 0.001 against 0.000 (29 px, p 0.125).
- Reported whatever it shows: feasible searches at cap 0.10, 96 px / 29 px: capped seeded TPE 9 / 7 of 10, capped bisection 0 / 10, P x U TPE 6 / 7, random 8 / 8. At cap 0.20 (not what the capped searches optimized)
  all searches are feasible; mean utility 96 px 0.073 / 0.054 / 0.120 / 0.082 and 29 px 0.073 / 0.734 / 0.043 / 0.280 in the same order.
- **Why nothing wins: almost nothing useful is feasible.** Over the 1,000 evaluations per size of all five trained-attacker searches (21-a and 17-a, including tpe_nohaar_trained; descriptive, in-sample),
  92 and 91 are at or below 0.10 and the most useful of them has utility 0.006 (96 px) and 0.004 (29 px). At 0.20 the best is 0.466 and 0.768, at 0.30 0.790 and 0.888. No evaluation is at or below 0.05.
- Part of the cap is used up before any blur: end-to-end re-ID charges faces the detector misses at the clear rate, and with recall 0.931 (RetinaFace at 0.5, 30-image sample) that alone is about 0.07.
  With a 100-person gallery chance is another 0.01. So this result is about the whole pipeline and must not be read as "no blur holds the attacker below 10 %".
- Consequence: re-scoring the capped winners on 1,680 people (planned) would only re-score near-masks. Replaced by a regular strength grid, 21-b.
- No API cost.

## 2026-12-21-b — free: utility left under a re-ID cap, regular grid on all LFW people (mock review 1, S3)
Pre-registered before the run (analysis code `scripts/analyze_21b.py`, unit tests `tests/unit/test_scaled_grid.py`; dry run on made-up hits only). No LLM jobs.
- **scaled_grid** (`eval_scaled.py --grid`): face-relative gaussian 50 to 120 % in steps of 5 and pixelation with 4 to 12 blocks across the face, each at padding 0, 8 and 15 px (72 settings), plus clear and solid mask,
  on all 1,680 LFW people, ArcFace, both sizes. The settings come from no search. 10 parts per size, 20 jobs, expected 30-50 min each.
- a = trained-attacker accuracy on anonymized faces (gallery of about 840, detector misses not included), U = re-detection rate. 200 random halves of the people (seed 0): on half A take the most useful setting with a <= cap,
  report U and a on half B; no feasible setting counts as U = 0.
- **Primary** (per size, cap 0.10, means over splits on half B): U >= 0.50 and a <= 0.12 -> "a useful blur or pixelation setting under the cap exists at this size"; U < 0.20 -> "no blur or pixelation setting under the cap
  keeps faces detectable at this size"; otherwise no qualitative claim.
- Reported whatever they show: caps 0.05 and 0.20, each family alone, and the same caps on the end-to-end rate with RetinaFace's recall (0.9605 at 96 px, 0.9093 for 20-39 px faces at 29 px).
- Expected beforehand (written now so it cannot be fitted later): 29 px likely passes with pixelation, since tuned pixelation left 9.0 % among 840 people (17-b); 96 px is open. The end-to-end lines are nearly
  fixed by recall: at 29 px the misses alone are about 9 %, so a 10 % end-to-end cap cannot leave a useful setting.

## 2026-12-23 — results of 2026-12-21-b (`scripts/analyze_21b.py`, run on results of 21-b)
- All 20 jobs complete, no errors. Sanity: clear trained-attacker accuracy 0.987 (96 px) and 0.985 (29 px); solid mask 0.011 / 0.001 with re-detection 0.
- 1,680 people, 72 grid settings, 200 random halves; setting chosen on half A, numbers are half-B means.
- **Registered outcome, 29 px: a useful blur or pixelation setting under the cap exists.** Cap 0.10 on the trained attacker (anonymized faces, misses not included):
  pixelate_r7_p8 chosen in 200/200 splits, half-B re-detection U 0.802, trained re-ID 0.072 (rule: U >= 0.50 and a <= 0.12).
- **Registered outcome, 96 px: no qualitative claim.** Cap 0.10: U 0.438, re-ID 0.099 (chosen gaussian_r85_p0 82, gaussian_r90_p0 57, gaussian_r90_p8 32). Pixelation alone: U 0.274, re-ID 0.056.
- Reported whatever it shows, anonymized faces: cap 0.05: 96 px U 0.117 (pixelate_r7_p0), 29 px U 0.635 (pixelate_r6_p8, re-ID 0.023). Cap 0.20: 96 px U 0.807 (gaussian_r75_p8, re-ID 0.195), 29 px U 0.885 (pixelate_r6_p0).
  Gaussian blur alone never gets below about 0.057 re-ID at 96 px even at 120 % of the face width, where U is 0.15; pixelation gets lower at the same U.
- End to end (detector misses at the clear rate; RetinaFace recall 0.9605 / 0.9093): cap 0.10: 96 px U 0.256 (pixelate_r8_p0, risk 0.093); 29 px feasible in 9/200 splits only, U 0.005, as expected beforehand
  (misses alone are about 0.09). Cap 0.20: 96 px U 0.727, 29 px U 0.841. Cap 0.05: nothing useful at either size.
- Reading: on small faces a face-relative pixelation of about 7 blocks keeps 80 % of faces detectable at about 7 % trained re-ID for people it was not chosen on; on 96 px faces the same cap costs more than half the detections.
  Detector misses dominate an end-to-end cap at 29 px. This is one attacker (ArcFace); 23-a checks two others.
- No API cost.

## 2026-12-23-a — free: the 21-b grid against two other attackers (FaceNet, SFace)
Pre-registered before the run (analysis code `scripts/analyze_23a.py`, unit tests `tests/unit/test_cross_attacker.py`; dry run only on copies of 21-b files relabelled as FaceNet, output not read for any claim). No LLM jobs.
- Why: 21-b's only positive claim (29 px, cap 0.10) rests on one attacker (ArcFace), and the setting was chosen against that attacker. A security reader will ask whether it holds against a recognizer the defender did not tune against.
- **scaled_grid_xattk** (`eval_scaled.py --grid --recognizers facenet sface`): the same 72 face-relative settings plus clear and solid mask on all 1,680 LFW people, both sizes, trained LDA head on FaceNet and on SFace embeddings.
  20 parts per size, 40 jobs (21-b took about 40 min per part with 10 parts and one recognizer).
- **Primary** (29 px, cap 0.10, FaceNet; 200 halves, seed 0; choose on half A by FaceNet's trained accuracy, score half B): U >= 0.50 and a <= 0.12 -> "the 29 px result holds against a second attacker (FaceNet)";
  U < 0.20 -> "against FaceNet no setting under the cap keeps faces detectable at 29 px"; otherwise no claim.
- **Registered secondary** (29 px, cap 0.10): setting chosen on half A against ArcFace (21-b hits), its FaceNet accuracy on half B: <= 0.12 -> "a setting tuned against ArcFace stays under the cap against FaceNet";
  > 0.20 -> "the ArcFace-tuned setting does not hold against FaceNet"; otherwise no claim.
- Reported whatever they show: 96 px, SFace in place of FaceNet, the union of the three attackers (identified if any succeeds), caps 0.05 and 0.20, clear accuracy per attacker. If SFace fails to load the job still records FaceNet.
- Sanity: re-detection equal to 21-b within 0.002 for every setting (asserted).
- Expected beforehand (written now so it cannot be fitted later): FaceNet was the weaker attacker on clear and anonymized faces in 17-c, so the primary will likely pass; the union attacker is the informative number.

## 2026-12-23 — results of 2026-12-23-a (`scripts/analyze_23a.py`, run on results of 21-b and 23-a)
- All 40 jobs complete, no errors, no missing recognizer (about 7 min per job). Sanity holds: re-detection equal to 21-b within 0.002 for every setting (asserted). Clear trained accuracy: ArcFace 0.987 / 0.985, FaceNet 0.948 / 0.893, SFace 0.980 / 0.955 (96 / 29 px).
- **Registered primary (29 px, cap 0.10, FaceNet): the 29 px result holds against a second attacker (FaceNet).** Half-B U 0.979, FaceNet re-ID 0.040 (chosen gaussian_r50_p8 172/200).
- **Registered secondary (29 px, cap 0.10): a setting tuned against ArcFace stays under the cap against FaceNet.** pixelate_r7_p8 (200/200), half-B FaceNet re-ID 0.013 (U 0.802).
- Reported whatever it shows, 29 px cap 0.10: the same ArcFace-chosen setting leaves 0.010 to SFace and **0.088 to the union of the three attackers**; chosen against the union itself: U 0.801, 0.088 (pixelate_r7_p8). Cap 0.05 union: U 0.632.
- 96 px cap 0.10: chosen against the union U 0.307 (0.093); the ArcFace-chosen settings (U 0.438) leave 0.121 to the union, above the cap. Cap 0.20 union: U 0.740.
- **Descriptive, not registered: choosing against a weak attacker is unsafe.** Chosen against FaceNet alone, the grid picks gaussian at 50 % of the face width (U 0.98), which ArcFace's trained attacker defeats on 0.50 (29 px) and 0.59-0.61 (96 px) of faces (per-setting means, all people).
  Against SFace alone at 96 px it picks gaussian_r70_p15 (U 0.89, SFace 0.097), which ArcFace defeats on 0.27.
- No API cost.

## 2026-12-24-a — free: the 21-b strength grid on surveillance video (ChokePoint), three attackers
Pre-registered before the run (analysis code `scripts/analyze_24a.py`, unit tests `tests/unit/test_chokepoint_grid.py`, 4 pass on made-up hits; no smoke test on data in the loop container). No LLM jobs.
- Why: the only positive cap result (21-b, 23-a: at 29 px, pixelation with about 7 blocks keeps 80 % of faces detectable at 7 % trained re-ID) is on LFW still photos. 20-b showed that on ChokePoint the P x U choice leaves about half of the frames identifiable. A security reader will ask whether the cap setting holds on video, where the attacker holds a good still and sees poor frames.
- **chokepoint_grid** (`eval_chokepoint.py --grid`): the 72 face-relative settings of 21-b plus clear and solid mask, ChokePoint portal P1E (3 frames per track, as 17-c and 20-b), trained LDA head on ArcFace, FaceNet and SFace (fitted on grey LFW people, no portal person in training), both sizes (native and 29 px). 20 parts per size, 40 jobs.
- a = trained-attacker accuracy on anonymized frames (two folds averaged, detector misses not included, as in 21-b); U = re-detection by YuNet (IoU >= 0.5). Union: identified if any of the three succeeds.
- **Primary** (29 px, ArcFace, frames): the setting chosen on LFW in 21-b at 29 px under cap 0.10, **pixelate_r7_p8** (fixed before this run), on all ChokePoint frames: a <= 0.12 and U >= 0.50 -> "the LFW-chosen cap setting carries over to surveillance video at 29 px"; a > 0.20 -> "does not carry over"; otherwise no claim.
- **Secondary** (per size, cap 0.10, ArcFace, frames): 200 random halves of the portal people (seed 0); on half A the most useful setting with a <= cap, scored on half B (none feasible -> U = 0): U >= 0.50 and a <= 0.12 -> "on video a useful blur or pixelation setting under the cap exists at this size"; U < 0.20 -> "on video no setting under the cap keeps faces detectable at this size"; otherwise no claim.
- Reported whatever they show: pixelate_r7_p8 at native size, per attacker, union and tracks; the secondary with the union attacker and caps 0.05 / 0.20; choice counts.
- Expected beforehand (written now so it cannot be fitted later): open. ChokePoint frames are grey and low quality, which should help the defender, but the clear still in the gallery and the per-setting trained head helped the attacker in 20-b (about half of frames identified under the P x U choice, which kept faces detectable). Re-detection on ChokePoint was lower than on LFW for the same settings in 17-c, so U >= 0.50 may fail even where a passes.

## 2026-12-24 — results of 2026-12-24-a (`scripts/analyze_24a.py`, run on results of 24-a; the workflow's own summary step failed, the result files are complete)
- All 40 jobs complete, no missing recognizer. Sanity: clear re-detection 1.000; clear trained accuracy ArcFace 0.999 / 0.999, FaceNet 0.948 / 0.941, SFace 0.974 / 0.968 (native / 29 px); the 15 settings shared with 20-b match exactly (max difference 0.0000).
  872 frames / 297 tracks at native size (median 66 px), 757 / 285 at 29 px.
- **Registered primary (29 px, ArcFace, frames): no qualitative claim.** pixelate_r7_p8 (the LFW choice): U 0.007, trained re-ID 0.005 (tracks 0.011); union of three 0.010. Privacy passes, re-detection collapses (rule needed U >= 0.50).
- **Registered secondary, both sizes: "on video no blur or pixelation setting under the cap keeps faces detectable at this size".** Cap 0.10, ArcFace, 200 halves: native U 0.127, a 0.088 (pixelate_r10_p0 178/200); 29 px U 0.119, a 0.119 (pixelate_r9_p0 42, r8_p0 26, r9_p8 22). Rule U < 0.20.
- Reported whatever it shows: union attacker cap 0.10: U 0.122 / 0.107. Cap 0.05: U 0.049 / 0.066. Cap 0.20: U 0.210 / 0.217 (ArcFace), 0.183 / 0.212 (union). pixelate_r7_p8 at native: U 0.000, re-ID 0.011.
- Descriptive: the highest re-detection of any grid setting is 0.328 at native (pixelate_r12_p0) and 0.547 at 29 px (pixelate_r12_p0); gaussian 50 % of face width keeps 0.05-0.27 (native) depending on padding.
- Reading: the 21-b / 23-a cap result on LFW stills does not carry over to ChokePoint; it fails on detectability, not on privacy. As in 18-b, the data cannot separate the camera from ChokePoint's tight grey 96x96 crops (size, crop and sharpness all contribute). A test on full ChokePoint frames would need the full-frame release, which this fetch does not use.
- No API cost.

## 2026-12-25-a — free: is the person-detection cost an artefact of the padding? (mock review 2, S1)
Pre-registered before the run (analysis code `scripts/analyze_25a.py`, unit tests in `tests/unit/test_person_utility.py`, 11 pass; analysis dry-run only on copies of 20-a files relabelled as the new variants, output not read for any claim). No LLM jobs.
- Why: 19-b / 20-a found that YOLOX keeps 0.663 of person boxes under the 83 tuned settings (solid mask 0.591) and 0.885 for people with no anonymized face in their box. Mock review 2 asks whether this comes from the padding
  (each setting's own, up to about 15-25 px for the defaults) applied to every annotated WIDER face down to 8 px, which in crowds blanks bodies and neighbours.
- **person_pad0 / person_padrel / person_pad0_min20** (`eval_person_utility.py --breakdown` with `--pad 0`, `--pad rel0.15`, `--pad 0 --min-anon-face 20`): the same 366 WIDER val images, the same 103 settings
  (audit grid, best of every search in 16-a and 18-a, three defaults), YOLOX-S and HOG, agreement at IoU 0.5 and by face bin, as 20-a. Padding 0; padding 15 % of the face width; padding 0 with only faces of at least 20 px anonymized.
  10 parts each, 30 jobs, expected about 10 min each.
- **Primary** (YOLOX, tuned settings, mean overall agreement with padding 0): >= 0.85 -> "the person-detection cost is mostly the padding" (4.6 must change); <= 0.75 -> "the cost remains without padding"; otherwise no claim.
- **Secondary** (YOLOX, tuned, padding 0, people with no anonymized face): >= 0.95 -> "the bystander loss comes from the padding"; < 0.90 -> "it remains without padding"; otherwise no claim.
- Reported whatever they show: padrel and pad0_min20 overall and by bin, the defaults, the solid mask in each variant (blur-over-mask gap), HOG, count ratios. Sanity: same setting keys and reference boxes as 20-a; clear agreement 1.
- Expected beforehand (written now so it cannot be fitted later): open. The 20-a bins show the loss is about the same for faces under 16 px and over 40 px, which argues against padding as the main cause, since padding
  matters most relative to small faces; but the bystander loss (0.885) could well be padding spilling onto neighbours.

## 2026-12-25 — results of 2026-12-25-a (`scripts/analyze_25a.py`, run on results of 20-a and 25-a)
- All 30 jobs complete (workflow run 51692439514), no errors. Sanity holds (same setting keys and reference boxes as 20-a: 1,265 YOLOX and 290 HOG reference boxes, 366 images).
- **Registered primary (YOLOX, tuned, padding 0): no qualitative claim.** Mean agreement 0.813 (min 0.764), between the bars 0.75 and 0.85. With each setting's own padding it was 0.663.
- **Registered secondary (YOLOX, tuned, padding 0, people with no anonymized face): "the loss on people without an anonymized face comes from the padding".** 0.962 (bar 0.95); 0.885 with own padding.
- Reported whatever it shows (YOLOX, tuned): padding 15 % of face width 0.738; padding 0 and only faces >= 20 px anonymized 0.840. By face bin with padding 0: < 16 px 0.903, 16-39 px 0.801, >= 40 px 0.754 (own padding 0.652 / 0.620 / 0.638).
  Defaults: 0.825 with padding 0 (0.647 own). Solid mask: 0.742 with padding 0 (0.591 own); blur-over-mask gap about +0.07 in every variant. HOG tuned: 0.858 with padding 0 (0.739 own), loss still growing with face size (large-face bin 0.551).
- Reading: padding explains a little over half of the person-detection loss (0.663 -> 0.813) and almost all of the bystander loss; the rest sits on people whose own face is anonymized and grows with face size, so a face-only anonymizer still costs a person detector about a fifth of its boxes.
- No API cost.

## 2026-12-25-b — free: a fine-tuned attacker
Pre-registered before the run (code `scripts/eval_finetuned_attacker.py`, analysis `scripts/analyze_25b.py`; unit tests `tests/unit/test_finetuned_attacker.py` (random weights, synthetic crops: the split network equals the full forward pass, training separates synthetic identities, the time guard stops) and `tests/unit/test_analyze_25b.py` (verdict rules), 8 pass. No run on real data in the loop container; timing on 2 CPU cores with random weights: about 2 min stem features and about 40 min training per job). No LLM jobs.
- Why: the strongest attacker so far is a linear (LDA) head on frozen embeddings. McPherson et al. (2016) retrain the network on obfuscated faces; if that is much stronger, every trained-attacker number here is an under-estimate.
- **finetuned_attacker**: FaceNet (Inception-ResNet-v1, VGGFace2) with the stem frozen and everything from repeat_2 upwards (most of the parameters; the share is recorded) trained with a CosFace head (s 30, m 0.2; Adam 1e-4 network, 1e-2 head; batch 64; 15 epochs; random horizontal flip) on anonymized and clear photos of one fold of the 1,680 LFW people (the eval_scaled.py folds), then identification of the other fold: probe = anonymized photo, gallery = the other photo, as clear (ft_clear), anonymized like the probe (ft_matched) or the normalized mean of both (**ft_both, the registered attacker**). Folds swapped, accuracy averaged over people. The frozen-FaceNet LDA head runs on the same people in the same job.
  Six settings, one per job, both sizes (12 jobs): clear, the default gaussian_r70_p15, pixelate_r7_p8 (the 29 px cap setting of 21-b / 23-a), gaussian_r50_p8 (FaceNet's own choice in 23-a), pixelate_r10_p0 and pixelate_r12_p0 (the ChokePoint choices of 24-a). Fixed before the run; nothing tuned on the result.
- **Primary** (29 px, pixelate_r7_p8, ft_both): <= 0.12 -> "the 29 px cap setting holds against a fine-tuned attacker"; > 0.20 -> "a fine-tuned attacker defeats the 29 px cap setting"; otherwise no claim.
- **Secondary** (per size, mean over the five non-clear settings of ft_both minus frozen-FaceNet LDA): >= +0.05 -> "fine-tuning makes the attacker stronger than the linear head; linear-head numbers are lower bounds"; <= +0.01 -> "fine-tuning adds little over the linear head (FaceNet)"; otherwise no claim.
- Reported whatever they show: all settings, sizes and gallery variants, their best-of-three union (marked as such), re-detection, epochs run, and the 21-b / 23-a linear-head numbers for the same keys. A job that stops early on its time guard is reported as a lower bound.
- Sanity (asserted): frozen-FaceNet LDA equals 23-a's FaceNet trained accuracy for the same key within 0.005; re-detection equals 21-b within 0.002.
- Expected beforehand (written now so it cannot be fitted later): fine-tuning should beat the linear head on blurred faces, less so on coarse pixelation where the information is gone; with only four photos per training person it may also overfit. FaceNet is the weakest of the three recognizers on clear faces, so a pass would not cover ArcFace.

## 2026-12-26 — results of 2026-12-25-b (`scripts/analyze_25b.py`, run on results of 21-b, 23-a and 25-b; the workflow's own summary step failed, the result files are complete)
- All 12 jobs complete (workflow run 51784077356), 15 of 15 epochs in every fold, no time-guard stop. Sanity holds (frozen-FaceNet LDA equals 23-a within 0.005; re-detection equals 21-b within 0.002; asserted).
  Clear: fine-tuned ft_both 0.874 / 0.919 (29 / 96 px), frozen-FaceNet LDA 0.893 / 0.948: fine-tuning on four photos per person costs a little on clear faces.
- **Registered primary (29 px, pixelate_r7_p8, ft_both): "the 29 px cap setting holds against a fine-tuned attacker".** 0.067 (bar 0.12); frozen-FaceNet LDA 0.013, ArcFace LDA 0.071; best of the three fine-tuned galleries 0.107 (a best-of-three, reported only).
- **Registered secondary, both sizes: "fine-tuning makes the attacker stronger than the linear head; linear-head numbers are lower bounds" (FaceNet).** Mean lift over the five non-clear settings +0.105 (29 px), +0.111 (96 px); bar +0.05.
- Reported whatever it shows (ft_both vs frozen-FaceNet LDA vs ArcFace LDA), 29 px: gaussian_r70_p15 0.105 / 0.023 / 0.230; gaussian_r50_p8 0.193 / 0.035 / 0.501; pixelate_r10_p0 0.242 / 0.111 / 0.625; pixelate_r12_p0 0.451 / 0.351 / 0.867.
  96 px: gaussian_r70_p15 0.146 / 0.031 / 0.269; pixelate_r7_p8 0.050 / 0.013 / 0.029 (U 0.005); gaussian_r50_p8 0.265 / 0.064 / 0.612; pixelate_r10_p0 0.133 / 0.063 / 0.310; pixelate_r12_p0 0.321 / 0.190 / 0.696.
  Gallery: anonymized-like-probe (ft_matched) beats clear gallery on blur, clear gallery beats it on pixelation; ft_both is in between.
- Reading: fine-tuning multiplies FaceNet's success on anonymized faces by 1.3 to 5.4 (corrected 2026-12-29; first written as "2 to 5"), so every linear-head number in the paper is a lower bound for that recognizer. The fine-tuned FaceNet still stays below ArcFace's linear head on every setting except pixelate_r7_p8 at 96 px (0.050 vs 0.029, where re-detection is 0.005), so the ArcFace numbers are not shown to be loose by this run; a fine-tuned ArcFace (ONNX weights only) was not tested. The 29 px cap setting stays under the cap against all attackers tried (fine-tuned FaceNet 0.067, ArcFace LDA 0.071, union of linear heads 0.088).
- No API cost.

## 2026-12-26-a — free: two published anonymizers whose settings do not come from our searches (mock review 2, S2 and S4)
Pre-registered before the run (code `scripts/extra_anonymizers.py` via `eval_scaled.py --extra`, analysis `scripts/analyze_26a.py`; unit tests `tests/unit/test_extra_anonymizers.py`, 9 pass on synthetic images; the deface filter was checked pixel-for-pixel against `draw_det` / `scale_bb` of the deface 1.5.0 wheel on 200 random boxes (blur ellipse, blur box, mosaic): 0 mismatches. No run on real data in the loop container). No LLM jobs.
- Why: review 2 S2 asks for differentially private pixelization (Fan, DBSec 2018) as a baseline; S4 says our "no-search" default (gaussian 70 % of the face width) was itself picked after earlier searches. Both rows below take their settings from a published source.
- **extra_grid** (`eval_scaled.py --extra`, all 1,680 LFW people, both sizes, trained LDA head on ArcFace, FaceNet and SFace, as 21-b / 23-a), 12 settings in 4 parts per size, 8 jobs:
  clear and solid mask (controls); **DP-Pix at Fan's defaults** (b = 16 px cells, m = 16, eps = 0.5; Laplace scale 255 m / (b^2 eps) per cell and channel, truncated to [0, 255]; on the face region padded by 8 px); DP-Pix eps 0.1 and 1.0 (ends of Fan's eps sweep); DP-Pix m = 1; pixelate 16 px cells without noise; DP-Pix with 7 cells across the face (the cells of our 29 px cap setting) at m = 16 and m = 1, eps 0.5;
  **deface 1.5.0 default filter** (box grown by mask scale 1.3, mean filter with half the grown box as kernel, inside the inscribed ellipse); deface `--boxes`; deface `--replacewith mosaic` (20 px). deface's own CenterFace detector is not used: the filter is applied to the same face boxes as every other setting.
- **Primary 1** (per size, DP-Pix at Fan's defaults, union of the three trained attackers): a <= 0.10 and U >= 0.50 -> "DP-Pix at its published defaults is useful under the cap at this size"; U < 0.20 -> "DP-Pix at its published defaults removes detectability at this size"; otherwise no claim.
- **Primary 2** (per size, deface default filter, ArcFace trained attacker): a > 0.20 -> "the deface tool's default blur leaves more than a fifth of faces identifiable at this size"; a <= 0.10 -> "the deface tool's default blur stays under the cap at this size"; otherwise no claim.
- Reported whatever they show: every row, size and attacker; DP-Pix against the same cells without noise; the 7-cell DP-Pix rows against 21-b's pixelate_r7_p8. Sanity (asserted): clear and solid equal 21-b (U within 0.002, ArcFace trained within 0.005).
- Expected beforehand (written now so it cannot be fitted later): deface's kernel is about 80 % of the face width as a mean filter over a region 1.6 times the box, stronger than our 70 % gaussian, so primary 2 will likely say "under the cap" at both sizes, with low re-detection. DP-Pix at Fan's defaults leaves about 2 x 2 cells on a 29 px face (re-detection should collapse) and about 6 x 7 noisy cells on a 96 px face (open). DP-Pix's guarantee covers m = 16 changed pixels, far fewer than a face, so it does not by itself bound face re-identification.

## 2026-12-29 — results of 2026-12-26-a (`scripts/analyze_26a.py`, run on results of 21-b and 26-a)
- All 8 jobs complete, no errors. Sanity holds (clear and solid equal 21-b; asserted).
- **Registered primary 1, both sizes: "DP-Pix at its published defaults removes detectability at this size".** dppix_a16_m16_e0.5_p8: U 0.000 / 0.000 (96 / 29 px), union of the three trained attackers 0.021 / 0.009.
- **Registered primary 2, both sizes: "the deface tool's default blur stays under the cap at this size".** deface_blur_s1.3_ellipse: ArcFace trained 0.069 / 0.054, union 0.086 / 0.081; but U only 0.012 / 0.065.
- Reported whatever it shows: every DP-Pix variant keeps U <= 0.012 (eps 0.1 to 1, m 1 or 16, 16 px or 7 cells per face); the same 16 px cells without noise: U 0.001 / 0.000, union 0.035 / 0.033. DP-Pix with the 7 cells of the 29 px cap setting (m 1, eps 0.5): U 0.004 against 0.803 for 21-b's pixelate_r7_p8 without noise. deface `--boxes` 0.075 / 0.064 ArcFace (U 0.000 / 0.003); deface mosaic 0.017 / 0.016 (U 0.000).
- Reading: both published defaults sit at the mask end: under the cap, nothing detectable. Neither tests the middle of the trade-off where the tuned settings sit.
- No API cost.

## 2026-12-29-a — free: a fine-tuned ArcFace (mock review 3, P2')
Pre-registered before the run (code `scripts/eval_finetuned_arcface.py`, analysis `scripts/analyze_29a.py`; unit tests `tests/unit/test_finetuned_arcface.py` (a small random residual network exported to ONNX: the conversion matches onnxruntime, the cut network equals the full forward pass, only the top trains, training separates synthetic identities) and `tests/unit/test_analyze_29a.py` (verdict rules), 8 pass, and the 25-b tests still pass after a small refactor of `eval_finetuned_attacker.py` (train-mode helper, preprocessing argument). The real buffalo_l file converted with onnx2torch 1.5.15 matches onnxruntime within 1e-6. The whole script ran end to end on fake crops; no run on real data in the loop container (LFW is not reachable from it). Timing on 2 CPU cores: about 0.05 s per crop for the cached stem, about 2.1 s per batch of 64 for training, so about 2 min per epoch and 60-80 min per job). Analysis dry-run only on copies of 25-b files relabelled as 29-a, output not read for any claim. No LLM jobs.
- Why: review 3 says the paper's residual-risk headline (22.4 % / 15.3 %) and every ArcFace number come from a linear head on frozen ArcFace, while 25-b found a fine-tuned FaceNet 1.3 to 5.4 times as strong as FaceNet's own linear head. If ArcFace behaves the same, the headline understates the risk.
- **finetuned_arcface**: ArcFace buffalo_l (w600k_r50), converted to PyTorch with onnx2torch, cut after its 21st residual addition; the fourth stage, output batch norm, projection and feature batch norm (about 60 % of the parameters) are trained, everything else is frozen and cached. Otherwise exactly 25-b: CosFace head (s 30, m 0.2), Adam 1e-4 / 1e-2, batch 64, 15 epochs, random flip, anonymized and clear photos of one fold of the 1,680 LFW people (eval_scaled.py folds), identification of the other fold with ft_clear, ft_matched and **ft_both (registered)**; folds swapped. The frozen-ArcFace LDA head runs on the same people and crops in the same job.
  The six settings of 25-b, one per job, both sizes (12 jobs): clear, gaussian_r70_p15 (the default), pixelate_r7_p8 (the 29 px cap setting), gaussian_r50_p8, pixelate_r10_p0, pixelate_r12_p0. Fixed before the run; nothing tuned on the result.
- Two CPU details found while testing, both handled in the script and logged: about 30,000 weights of the ONNX file are float32 denormals (set to 0; embeddings change by < 1e-5), and creating an onnxruntime session switches PyTorch's flush-denormal mode off, which made a training step 5-6 times slower; all onnxruntime work now happens before PyTorch starts its threads.
- **Primary** (per size, mean over the five non-clear settings of ft_both minus frozen-ArcFace LDA): >= +0.05 -> "fine-tuning makes ArcFace stronger than its linear head; the paper's ArcFace rates are lower bounds" (the abstract and the residual-risk paragraph must then say so, with the size of the lift); <= +0.01 -> "fine-tuning adds little over ArcFace's linear head"; otherwise no claim. If a job of that size stopped early on time and the lift is below +0.05, no "adds little" claim.
- **Secondary** (29 px, pixelate_r7_p8, ft_both): <= 0.12 -> "the 29 px cap setting holds against a fine-tuned ArcFace"; > 0.20 -> "a fine-tuned ArcFace defeats the 29 px cap setting"; otherwise no claim.
- Reported whatever they show: every setting, size and gallery variant and their best-of-three union (marked as such); the ratio per setting; each fold separately (review 3 asks whether the multiplier is stable); re-detection; epochs run; 25-b's fine-tuned FaceNet for the same keys and the union of the two fine-tuned attackers (marked as such).
- Sanity (asserted): re-detection equals 25-b within 0.002; frozen-ArcFace LDA equals 21-b's ArcFace trained accuracy within 0.005 where 21-b has the key; converted network within 1e-3 of onnxruntime.
- Expected beforehand (written now so it cannot be fitted later): a smaller lift than FaceNet's (+0.105 / +0.111), because ArcFace's linear head is already strong (0.50 on gaussian_r50_p8 at 29 px) and its backbone was trained on far more identities, while four photos per training person invite overfitting (fine-tuned FaceNet lost a little on clear faces). Most likely between +0.01 and +0.05 (no claim), with the largest gains on blur. The 29 px cap setting most likely stays under 0.12.


## 2026-12-29 — results of 2026-12-29-a (`scripts/analyze_29a.py`, run on results of 21-b, 25-b and 29-a)
- All 12 jobs complete (workflow run 52419295128), 15 of 15 epochs in every fold, no time-guard stop; the curl errors in the run logs are retried model downloads. Sanity holds (converted network within 1e-3 of onnxruntime; re-detection equals 25-b within 0.002; frozen-ArcFace LDA equals 21-b within 0.005; asserted).
  Clear: ft_both 0.984 / 0.988 (29 / 96 px), frozen-ArcFace LDA 0.985 / 0.987: no loss on clear faces (unlike FaceNet in 25-b).
- **Registered primary, both sizes: "fine-tuning makes ArcFace stronger than its linear head; the paper's ArcFace rates are lower bounds".** Mean lift over the five non-clear settings +0.080 (29 px), +0.076 (96 px); bar +0.05. Stable across folds: +0.083 / +0.078 (29 px), +0.080 / +0.073 (96 px).
- **Registered secondary (29 px, pixelate_r7_p8, ft_both): no qualitative claim.** 0.171 (bars 0.12 / 0.20); frozen-ArcFace LDA 0.071; best of the three fine-tuned galleries 0.256 (best-of-three, reported only); union with 25-b's fine-tuned FaceNet 0.203 (reported only).
- Reported whatever it shows (ft_both vs frozen-ArcFace LDA, ratio), 29 px: gaussian_r70_p15 0.315 / 0.230 (1.37); gaussian_r50_p8 0.605 / 0.501 (1.21); pixelate_r10_p0 0.714 / 0.625 (1.14); pixelate_r12_p0 0.891 / 0.867 (1.03).
  96 px: gaussian_r70_p15 0.365 / 0.269 (1.36); pixelate_r7_p8 0.095 / 0.029 (3.30; U 0.005); gaussian_r50_p8 0.686 / 0.612 (1.12); pixelate_r10_p0 0.406 / 0.310 (1.31); pixelate_r12_p0 0.746 / 0.696 (1.07).
  Gallery: clear gallery (ft_clear) beats anonymized-like-probe (ft_matched) on every setting except 96 px pixelate_r7_p8; ft_both is close to ft_clear.
- Reading: fine-tuning ArcFace adds about 8 points on average (ratios 1.03 to 3.30, largest where the linear head is weakest), so every ArcFace linear-head rate is a lower bound by roughly that much. The 29 px cap setting, under the 0.10 cap against every linear head and fine-tuned FaceNet, is at 0.171 against a fine-tuned ArcFace: the statement "stays under the cap against all attackers tried" no longer holds (the registered secondary makes no claim either way, between 0.12 and 0.20).
- No API cost.

## 2026-12-29-b — free: a semi-transparent mask, and the fine-tuned attacker on the solid mask (mock review 4)
Pre-registered before the run (analysis code `scripts/analyze_29b.py`, unit tests `tests/unit/test_opacity_mask.py`, 7 pass on synthetic images; no run on real data in the session container). No LLM jobs.
- Why: Korshunov et al. (SPIE 8856, 2013) recommend a black mask at 90 % opacity because faces stay detectable while recognition by classical recognizers drops. That is the corner no blur here reached (detectable, not identifiable), and it was never tested against an attacker who knows the opacity. Separately, the solid mask is what we recommend, and the fine-tuned attacker of 29-a was never run on it.
- **opacity_grid** (`eval_scaled.py --opacity`): opacity 80, 90, 95, 98 %, padding 8, each as released and after the attacker divides by (1 - opacity) again (`_inv`), with clear and solid as controls; all 1,680 LFW people, both sizes, three recognizers. 5 parts per size, 10 jobs. The attacker is given the mask's position, which is visible in the frame.
- **finetuned_solid** (`eval_finetuned_arcface.py --settings solid`): exactly the attacker of 29-a. 2 jobs do the work, 8 write an empty result.
- U is measured on the released image, never on the inverted one. a = the better of the plain attacker (840-person gallery) and the trained linear head, ArcFace.
- **Primary 1** (per size, 90 %, inverted view): U >= 0.50 and a <= 0.12 -> "a 90 % mask is useful under the cap even against an attacker who inverts it"; a > 0.20 -> "an attacker who knows the opacity defeats the 90 % mask"; otherwise no claim.
- **Primary 2** (per size, solid mask, ft_both): a <= 0.05 -> "the solid mask holds against a fine-tuned attacker"; a > 0.10 -> "it does not hold"; otherwise no claim.
- Reported whatever they show: the other opacities, the released view, FaceNet and SFace, the matched gallery, ft_clear and ft_matched. Sanity (asserted): clear and solid equal 21-b.
- Expected beforehand (written now so it cannot be fitted later): at 90 % the 8-bit image keeps about 26 grey levels, so inversion should restore nearly everything (a close to the clear rate); the open part is whether YuNet still finds the face. The solid mask should stay near the linear head's 1.1 % and 0.1 %.

## 2026-12-29 — results of 2026-12-29-b (`scripts/analyze_29b.py`, run on results of 21-b and 29-b)
- All 20 jobs complete (8 of them empty by design); sanity against 21-b holds.
- **Registered primary 1, both sizes: "an attacker who knows the opacity defeats the 90 % mask".** U 0.973 / 0.802 (96 / 29 px), a 0.988 / 0.985 after inversion, equal to clear faces (0.988 / 0.985).
- **Registered primary 2, both sizes: "the solid mask holds against a fine-tuned attacker".** ft_both 0.0095 / 0.0018 (ft_clear 0.0065 / 0.0030, ft_matched 0.0068 / 0.0000); linear head 0.0110 / 0.0012.
- Reported whatever it shows: inversion is not even needed. On the released 90 % image plain ArcFace names 0.976 / 0.949 and SFace 0.869 / 0.713, while plain FaceNet names 0.058 / 0.017: with FaceNet alone the mask would have looked useful under the cap (U 0.973 / 0.802). 95 %: U 0.307 / 0.053, ArcFace 0.737 / 0.762 released, 0.989 / 0.984 inverted. 98 %: U 0.000 / 0.000, ArcFace 0.267 / 0.204 released, 0.985 / 0.972 inverted: no detector finds the face and the attacker names almost everyone.
- Limit: frames are uncompressed 8-bit images; compression may remove part of what inversion uses (next run).
- No API cost.

## 2026-12-29-c — free: settings just under the cap against a fine-tuned ArcFace; semi-transparent masks after compression
Pre-registered before the run (analysis code `scripts/analyze_29c.py`, unit tests in `tests/unit/test_opacity_mask.py`, 9 pass on synthetic images). No LLM jobs.
- Why (1): 21-b's rule picked the most useful setting under the cap for a linear head (29 px, 7 blocks, U 0.803, a 0.071), and 29-a showed 0.171 for it after fine-tuning. The grid also holds a coarser setting, 6 blocks with padding 8, at U 0.632 and a 0.021. If that one holds, "no useful setting survives a fine-tuned attacker" would be wrong, and the paper must say so. It was picked from the 21-b grid as the most useful setting with a <= 0.05, before any fine-tuned number for it existed.
- Why (2): real footage is compressed; 29-b used uncompressed frames.
- **finetuned_coarse**: the attacker of 29-a on pixelate_r6_p8, pixelate_r6_p15, pixelate_r5_p0, gaussian_r85_p0 and gaussian_r90_p8 (the last two are 21-b's choices at 96 px), both sizes, 10 jobs.
- **opacity_jpeg**: 90 and 95 % masks, whole frame compressed at JPEG quality 75, 50 and 30, released and inverted, 1,680 people, three recognizers, both sizes, 10 jobs. JPEG stands in for a video codec, which adds temporal prediction.
- **Primary 1** (29 px, pixelate_r6_p8, ft_both): U >= 0.50 and a <= 0.12 -> "a useful setting under the cap holds against a fine-tuned ArcFace"; a > 0.20 -> "defeated"; otherwise no claim.
- **Primary 2** (per size, 90 %, quality 75, inverted; a = better of plain and trained ArcFace, U on the released frame): a > 0.20 -> "compression does not protect the 90 % mask"; U >= 0.50 and a <= 0.12 -> "useful under the cap once compressed"; otherwise no claim.
- Reported whatever they show: everything else above.
- Expected beforehand (written now so it cannot be fitted later): (1) open, by 29-a's ratios (2.4 at 7 blocks, 3.3 at the coarsest setting) about 0.05 to 0.07, so it probably holds on photos; (2) quality 75 should leave most of the face, quality 30 may not.

## 2026-12-29 — results of 2026-12-29-c (`scripts/analyze_29c.py`)
- All 20 jobs complete, 15 of 15 epochs.
- **Registered primary 1 (29 px, pixelate_r6_p8): "a useful setting under the cap holds against a fine-tuned ArcFace".** U 0.632, ft_both 0.0735 (ft_clear 0.0565, ft_matched 0.0387; linear head 0.021). On the video of 24-a the same setting keeps 0.009 of faces detectable.
- **Registered primary 2, both sizes: "compression does not protect the 90 % mask".** Quality 75, inverted: a 0.985 / 0.636 (96 / 29 px), U of the released frame 0.957 / 0.648.
- Reported whatever it shows, fine-tuned (ft_both; U): 29 px pixelate_r6_p15 0.073 (0.542), pixelate_r5_p0 0.135 (0.780), gaussian_r85_p0 0.143 (0.421), gaussian_r90_p8 0.149 (0.626); 96 px gaussian_r85_p0 0.156 (0.474), gaussian_r90_p8 0.152 (0.462), pixelate_r6_p8 0.081 (0.001).
  90 % mask at quality 50: 96 px 0.960 inverted (U 0.926); 29 px 0.230 released, 0.178 inverted (U 0.507). Quality 30: 96 px 0.746 released (U 0.895); 29 px 0.070 released (U 0.369). FaceNet alone would call the compressed mask safe everywhere on the released frame (at most 0.041).
- Reading: 21-b's rule (most useful under the cap for a linear head) picks a setting that a fine-tuned attacker pushes over the cap; one step coarser holds on photos. Heavy compression, not the mask, hides small faces.
- No API cost.

## 2026-12-29-d — free: a restoring attacker; 6 blocks against a second fine-tuned recognizer; semi-transparent masks on video (mock review 2026-12-29b)
Pre-registered before the run (analysis code `scripts/analyze_29d.py`, unit tests `tests/unit/test_restorer.py`, 4 pass on synthetic images; no run on real data in the session container). No LLM jobs.
- Why: the paper calls its rates lower bounds without probing a restoring attacker; the 6-block setting was tested after 7 blocks had failed, against one fine-tuned recognizer only; the 90 % mask was recommended partly on ChokePoint and tested by us on photos only.
- **restorer** (`scripts/eval_restorer.py`): a small U-Net (width 16, 15 epochs, L1) learns anonymized crop -> clear full-resolution crop on the LFW people with exactly one photo, none of whom is tested; then frozen ArcFace, plain and with the linear head refitted on restored crops. gaussian_r70_p15, gaussian_r50_p8, pixelate_r7_p8, pixelate_r6_p8, gaussian_r85_p0, both sizes, 10 jobs. This is a modest restorer, not Revelio's diffusion model.
- **finetuned_facenet_coarse**: the attacker of 25-b on pixelate_r6_p8 and pixelate_r6_p15, both sizes (4 jobs work, 6 are empty).
- **chokepoint_opacity**: the grid of 29-b on the frames of 24-a, three recognizers, 10 jobs.
- best = the better of the plain attacker (840-person gallery) and the linear head, frozen ArcFace.
- **Primary 1** (per size, mean over the five settings of best after minus best before restoration): >= +0.05 -> "restoring the face strengthens the attacker"; <= +0.01 -> "restoration by this network adds little"; otherwise no claim.
- **Primary 2** (29 px, pixelate_r6_p8, identified if the fine-tuned ArcFace of 29-c or the fine-tuned FaceNet succeeds): a <= 0.12 -> "holds against either"; a > 0.20 -> "defeated"; otherwise no claim.
- **Primary 3** (per size, video frames, 90 % mask as released, ArcFace best): a > 0.20 -> "the 90 % mask does not hide people on this video either"; U >= 0.50 and a <= 0.12 -> "useful under the cap on video"; otherwise no claim.
- Reported whatever they show: every setting, size, opacity, view and recognizer.
- Expected beforehand (written now so it cannot be fitted later): (1) small, L1 restorers average identity away, so between -0.05 and +0.05; (2) FaceNet was the weaker attacker, so the union should land near 0.09 to 0.11; (3) as on photos at native size, open at 29 px because the frames are dark and grey.

## 2026-12-29 — results of 2026-12-29-d (`scripts/analyze_29d.py`)
- All 30 jobs complete.
- **Registered primary 1, both sizes: "restoring the face strengthens the attacker".** Mean change of best +0.182 (96 px) and +0.222 (29 px), far above what was expected. Before -> after: 96 px gaussian_r70_p15 0.269 -> 0.501, gaussian_r50_p8 0.612 -> 0.852, gaussian_r85_p0 0.101 -> 0.249, pixelate_r7_p8 0.029 -> 0.206, pixelate_r6_p8 0.020 -> 0.131; 29 px gaussian_r70_p15 0.230 -> 0.472, gaussian_r50_p8 0.501 -> 0.773, gaussian_r85_p0 0.089 -> 0.224, pixelate_r7_p8 0.071 -> 0.368, pixelate_r6_p8 0.021 -> 0.185.
- **Registered primary 2 (29 px, 6 blocks): "holds against either fine-tuned recognizer".** FaceNet 0.028, ArcFace 0.074, union 0.090. But the restoring attacker reaches 0.185 on the same setting: 29-c's "a useful setting under the cap holds against a fine-tuned ArcFace" stays literally true and is not a statement about the strongest attacker.
- **Registered primary 3, both sizes: "the 90 % mask does not hide people on this video either".** Released 90 % mask on ChokePoint frames: ArcFace 0.885 / 0.880, U only 0.045 / 0.021; inverted 0.978 / 0.988. FaceNet 0.000 released, 0.917 / 0.880 inverted. SFace 0.062 / 0.050 released, 0.921 / 0.896 inverted. 95 %: ArcFace 0.664 / 0.651 released. 98 %: 0.127 / 0.095 released, 0.381 / 0.258 inverted. Solid: 0.000.
- No API cost.

## 2026-12-29-e — free: control and remaining candidates for the restoring attacker
Pre-registered before the run (analysis code `scripts/analyze_29e.py`, unit test in `tests/unit/test_restorer.py`). No LLM jobs.
- Why: 29-d's attacker is much stronger than expected, so it needs a control in which the face is gone, and every setting that could still be useful under the cap has to face it, not only the two we had picked.
- **restorer_more**: `scripts/eval_restorer.py` unchanged, on the solid mask (control), on the grid settings of 21-b with U >= 0.50 and linear head <= 0.10 at 29 px that 29-d did not cover (pixelate_r5_p0, pixelate_r7_p15, pixelate_r6_p15, gaussian_r95_p15, gaussian_r95_p8), and, reported only, pixelate_r5_p8, pixelate_r10_p0 and pixelate_r12_p0. Both sizes, 18 jobs.
- **Control** (per size): solid mask, best <= 0.02 after restoration; otherwise the attacker's numbers are not used.
- **Primary** (29 px; the seven candidates of 29-d and this run; at 96 px the grid has none): all above 0.12 -> "no setting of the grid stays useful under the cap against the restoring attacker"; one at or below 0.10 -> "at least one setting survives"; otherwise no claim.
- Expected beforehand (written now so it cannot be fitted later): the control passes; the candidates land between 0.15 and 0.40, pixelate_r6_p15 closest to the bar.

## 2026-12-29 — results of 2026-12-29-e (`scripts/analyze_29e.py`)
- All 18 jobs complete.
- **Control passes at both sizes:** solid mask 0.0104 / 0.0030 after restoration (0.0110 / 0.0030 before).
- **Registered primary (29 px): "no setting of the grid stays useful under the cap against the restoring attacker".** Seven candidates, before -> after: pixelate_r7_p8 0.071 -> 0.368, pixelate_r7_p15 0.061 -> 0.373, pixelate_r6_p8 0.021 -> 0.185, pixelate_r6_p15 0.021 -> 0.177, pixelate_r5_p0 0.081 -> 0.180, gaussian_r95_p8 0.096 -> 0.144, gaussian_r95_p15 0.100 -> 0.149. At 96 px the grid has no candidate even for the linear head.
- Reported: pixelate_r5_p8 at 29 px 0.078 with U 0.422, below the bar for "useful"; pixelate_r10_p0 0.593 / 0.782 and pixelate_r12_p0 0.840 / 0.911 (96 / 29 px).
- No API cost.

## 2026-12-29-f — free: the restoring attacker after compression, with equal training people, other seeds, published defaults, and on video (mock review 2026-12-29c)
Pre-registered before the run (analysis code `scripts/analyze_29f.py`, unit tests in `tests/unit/test_restorer.py`, 6 pass on synthetic images; the new code paths were run end to end on random images and embeddings, where the attack stays at chance). No LLM jobs.
- Why: 29-d and 29-e attacked uncompressed frames; the restoring attacker learned from 4,069 more people than the linear head; one seed per cell; not run on video or on the published defaults.
- **restorer_opts** (16 jobs per size): JPEG quality 75 and 50 (training and test frames) on gaussian_r70_p15, pixelate_r7_p8, pixelate_r6_p8; the network trained per fold on the linear head's 840 people for the same number of steps (`@fold`); seeds 1 and 2; the deface default; DP-Pix at Fan's defaults; pixelate_r4_p0 and gaussian_r100_p8 (more detectable than the 5-block setting, never restored). Every job also fits the linear head on unrestored crops with the 4,069 people added (`head_more`) and records how often the detector finds nothing and the clear frame's box is used (`fallback`).
- **chokepoint_restore** (4 jobs per size work): the network trained on grey photos of the one-photo LFW people at the probes' face width, applied to the video frames of 24-a; gaussian_r50_p8, gaussian_r70_p15, pixelate_r7_p8 and the solid mask as a control. ArcFace.
- **Primaries 1 to 5** exactly as in the header of `scripts/analyze_29f.py`, fixed with this entry.
- Reported whatever they show: everything else listed there.
- Expected beforehand (written now so it cannot be fitted later): (1) smaller gain than without compression, still above +0.05; (2) no rescue at quality 75, open at 50; (3) most of the gain stays; (4) above 0.10 at 96 px, open at 29 px; (5) smaller than on photos because the training photos are another domain, open.

## 2026-12-29 — results of 2026-12-29-f (`scripts/analyze_29f.py`)
- All working jobs complete (32 restorer_opts, 8 chokepoint_restore; the other parts are empty by design).
- **Registered primary 1, both sizes: "restoring still strengthens the attacker after compression".** Quality 75: +0.126 (96 px), +0.110 (29 px). At quality 50 the 70 % blur at 29 px gains almost nothing (0.160 -> 0.167).
- **Registered primary 2 (29 px): no claim.** pixelate_r6_p8 at quality 50: U 0.608, 0.117 after restoration, between the bars.
- **Registered primary 3: "the gain comes from restoring, not from more people".** +0.209 over the linear head with 4,069 people added.
- **Registered primary 4, both sizes: the deface default stays under the cap** after restoration (0.051 / 0.042).
- **Registered primary 5, both sizes: "restoring strengthens the attacker on this video too".** +0.169 (native), +0.114 (29 px). Solid mask 0.000.
- Reported: seeds within 1.6 points; pixelate_r4_p0 at 29 px 0.067 with U 0.455; gaussian_r100_p8 0.154 / 0.123; DP-Pix 0.027 / 0.006.
- Expected (4) was wrong at 96 px: deface did not pass 0.10. The rest came out as expected.
- No API cost.

## 2026-12-30-a — free: a mask that keeps the face detectable, the settings nearest the cap, a published restorer design, H.264 (mock review 2026-12-29d)
Pre-registered before the run (analysis code `scripts/analyze_30a.py`; unit tests `tests/unit/test_average_face.py`, `test_restorer.py`). No LLM jobs. Method `r30a`, one job per repeat.
- Why: the review asks for an anonymizer that tries to keep faces detectable, a published restorer, a video codec, and the restoring attacker on the settings nearest the cap. Third-party anonymizers and restorers are not installed; the two below are written from the published descriptions.
- **Average-face mask** (`avgface`): a solid mask with one fixed picture, the average of the one-photo LFW people, in the face box; k-Same (Newton et al. 2005) with k = everybody. Plain and trained attackers with three recognizers, the restoring attacker, the fine-tuned ArcFace; re-detection also by RetinaFace (0.5) and Haar cascades; on ChokePoint; person boxes on WIDER FACE with paddings 0, 8 and 15 next to the solid mask and the 70 % blur.
- **Near the cap:** gaussian 80 % pad 0, 85 % pad 8, 90 % pads 0, 8, 15 and pixelate 8 blocks pads 8, 15, restoring attacker.
- **`@fant`:** our reimplementation of the Fantomas autoencoder (Todt et al. 2024): layers, SSIM loss, learning rate, batch size, schedule and stopping rule as published; channel counts, optimizer and validation split are ours because the text does not give them; 112 px input. A job stopped by the time limit counts with its best weights.
- **`@h23`, `@h33`:** libx264 at CRF 23 and 33, the last frame of a 12-frame clip that pans one pixel per frame, training and test frames alike.
- **ChokePoint:** 70 % blur and 7 blocks repeated to store the fallback share, which 29-f did not.
- **Primaries 1 to 6** exactly as in the header of `scripts/analyze_30a.py`, fixed with this entry.
- Expected beforehand (written now so it cannot be fitted later): (1) useful at both sizes, attackers near the solid mask's 1 %, since only the box carries information; (2) the same on video; (3) open; (4) all over the cap; (5) the published design is weaker on these 4,069 photos; (6) a gain at 96 px, open at 29 px.

## 2026-12-30 — results of 2026-12-30-a (`scripts/analyze_30a.py`)
- All 46 jobs complete.
- **Registered primary 1, both sizes: the average-face mask (padding 8) is "useful under the cap".** U 0.994 at both sizes (RetinaFace and Haar 0.98 or more). Strongest attacker 0.092 (96 px, fine-tuned ArcFace) and 0.006 (29 px). With padding 0 the linear head already reaches 0.139 / 0.066: what identifies people is the rim around the box, not the drawn face.
- **Registered primary 2, both sizes: "useful under the cap" on video.** U 1.000 / 0.938, frames at most 0.009 / 0.013.
- **Registered primary 3: no claim.** Average face 0.643 against solid 0.619 of the person boxes at padding 8 (+0.024). At padding 0: 0.903 against 0.742.
- **Registered primary 4, both sizes: "the settings nearest the cap are over it".** Lowest after restoration 0.262 (2 settings, 96 px) and 0.174 (6 settings, 29 px); 8 blocks at 29 px go from 0.12 to 0.46.
- **Registered primary 5: "ours is stronger"**, by 0.261. The Fantomas-style network, trained on the same 4,069 photos, does worse than no restoration on the 70 % blur. This says how it does with little data, not what the published system reaches with its own.
- **Registered primary 6, both sizes: "restoring still strengthens the attacker after H.264"** (CRF 23): +0.123 / +0.109. The 70 % blur at 29 px gains almost nothing (0.166 -> 0.175).
- Fallback shares on video: 70 % blur 0.958 / 0.963, 7 blocks 1.000 / 0.993.
- **Consequence for earlier runs:** where no face is found, our attackers cut the crop with the box alone, so under a solid mask they see only black. The average-face mask shows that an aligned crop also contains a rim that carries identity. The solid-mask rates so far (about 0.01) come from an attacker who does not look at the rim. Tested next.
- No API cost.

## 2026-12-30-b — free: the average-head mask, and an attacker who aligns on the box when no face is found
Pre-registered before the run (analysis code `scripts/analyze_30b.py`; unit tests `tests/unit/test_average_face.py`). No LLM jobs. Method `r30b`.
- Why: see the consequence above. A drawn face with a margin relative to the face size should hide the rim; the solid mask, deface, DP-Pix and the coarse pixelations have to face an attacker who aligns on the box.
- **avghead_qN:** the average picture cut wider, region = box grown by N % of the face width on every side; **blackbox_qN:** the same region black.
- **`@box`:** where the detector finds no face in the anonymized frame, the crop is aligned on the landmarks of an average face in the known box.
- **Primaries 1 to 6** exactly as in the header of `scripts/analyze_30b.py`, fixed with this entry. For primary 1 the result of the narrower mask of 30-a is known.
- Expected beforehand (written now so it cannot be fitted later): (1) useful, strongest attacker below 0.05 at 96 px; (2) open, between 0.02 and 0.10; (3) open; (4) useful; (5) the drawn head gives boxes back; (6) the attacker was too weak.

## 2026-12-30 — results of 2026-12-30-b (`scripts/analyze_30b.py`)
- All 42 jobs complete.
- **Registered primary 1, both sizes: the average-head mask with a 25 % margin is "useful under the cap".** U 0.997 / 0.999, strongest attacker 0.005 / 0.005 (plain, linear head and three recognizers, restored, fine-tuned ArcFace). Margin 10 %: 0.074 / 0.050. Margin 40 %: 0.005 / 0.006.
- **Registered primary 2, both sizes: "the opaque mask holds against an attacker who aligns on the box"**, but at 96 px only just: 0.045 (bar 0.05) with 15 px padding, four times the 0.010 found before. With 8 px padding the linear head reaches 0.083. A black mask with a 25 % margin: 0.011 / 0.009.
- **Registered primary 3, both sizes: the deface default "stays under the cap"**: 0.072 / 0.064.
- **Registered primary 4, both sizes: "useful under the cap" on video**: U 1.000, frames 0.002 / 0.000.
- **Registered primary 5: "the drawn head gives person boxes back"**: 0.817 against 0.620 (+0.197).
- **Registered primary 6 (96 px): "our attacker was too weak where no face is found"** (+0.131). 7 blocks 0.206 -> 0.322, 6 blocks 0.131 -> 0.223, 4 blocks 0.034 -> 0.221. At 29 px: +0.049; 4 blocks 0.067 -> 0.172, so the setting named in the paper as the most detectable one under the cap is over it.
- Video, aligned on the box, restored: 70 % blur 0.376 / 0.244 of frames (tracks 0.512 / 0.326), 7 blocks 0.063 / 0.119.
- Expected (3) at 96 px was open; the rest came out as expected.
- No API cost.

## 2026-12-30-c — free: attackers who look around the mask, and ChokePoint's full frames (mock review 2026-12-30c)
Pre-registered before the run (analysis code `scripts/analyze_30c.py`; unit tests `tests/unit/test_fullframe.py`; both new scripts run end to end on synthetic data). No LLM jobs. Method `r30c`.
- Why: the average-head mask with a 25 % margin covers nearly the whole aligned crop our recognizers see, so 30-b's 0.005 follows largely from the construction. ChokePoint's 96 x 96 crops are smaller than the masked region of the median face, so 30-b's video result for that mask says nothing about it.
- **eval_context:** the same LFW photos seen in squares of 2 and 3 face widths and whole, by ArcFace and by an ImageNet ResNet-50, plain, matched (gallery photo masked alike) and with the linear head; controls with the hair removed (blackbox_q60) and with the column of head and body removed (bgonly_q60). Share of real pixels per view. ArcFace fine-tuned on the views of 2 and 3 widths at 96 px.
- **eval_fullframe:** the frames of 24-a cut from the full colour frames of all sequences whose archives download, 400 px windows. A probe counts if YuNet's face contains the annotated eyes.
- **Primaries 1 to 5** exactly as in the header of `scripts/analyze_30c.py`, fixed with this entry.
- Expected beforehand (written now so it cannot be fitted later): (1) above the cap, because LFW often has two photos of a person from one event; (2) yes; (3) yes; (4) useful, since the still and the video share no clothes or background with the gallery; (5) open.

## 2026-12-30 — results of 2026-12-30-c (`scripts/analyze_30c.py`)
- All video and fine-tuning jobs complete. The two eval_context jobs were cut off by the 180-minute limit after 6 of 8 settings; the two controls (blackbox_q60, bgonly_q60) are missing and run again in 30-d. The analysis script was changed after the run only to print without them.
- **Registered primary 1:** 96 px: no claim (avghead_q25 0.104, ResNet-50 on 3 face widths; fine-tuned ArcFace 0.087 on 2 and 0.094 on 3 widths). 29 px: "what surrounds the mask stays under the cap" (0.089).
- **Registered primary 2:** not evaluable, control missing.
- **Registered primary 3, both sizes: "the drawn head does not change what the surroundings give away"** (+0.002 / +0.002).
- **Registered primary 4, both sizes: avghead_q25 is NOT useful under the cap on full frames.** U 1.000, but the view of 3 face widths names 0.210 (native, 95 % interval over the 25 people 0.13 to 0.30) and 0.177 (29 px, 0.11 to 0.25) of the frames; on the aligned face crop 0.003 / 0.002. The black mask over the same region: 0.219 / 0.202. The solid mask with 15 px: 0.279 / 0.207. This is what every mask leaves, not a property of the drawn head.
- **Registered primary 5, both sizes: "the blur keeps faces detectable once the surroundings are there".** 70 % blur: U 0.952 / 0.991 on full frames against 0.042 / 0.037 on the crops of the same frames. **The collapse of detectability on video reported since 17-c is an effect of the data set's 96 x 96 crops and not of the camera.** Restored: 0.564 / 0.449 of frames, 0.807 / 0.660 of tracks.
- The share of real pixels in the aligned crop is 0.0 for avghead_q25 and blackbox_q25 and 0.10 (96 px) for the solid mask, so the face-crop rates of 30-b for the 25 % margins follow from the construction.
- Expected (4) was wrong: the still and the video share more than the face (hair, build, perhaps clothes).
- No API cost.

## 2026-12-30-d — free: the video tests again, on full frames
Pre-registered before the run (analysis code `scripts/analyze_30d.py`; the sweep mode of `eval_fullframe.py` run end to end on synthetic data). No LLM jobs. Method `r30d`.
- Why: primary 5 of 30-c. Every statement about video that rests on the 96 x 96 crops has to be tested again: 17-c (order of the settings), 20-b (tuning on the camera), 24-a (cap on video), and the detectability of the settings tuned on LFW.
- **candidates:** the audit grid, the best configurations of 16-a and 18-a and the 60 random settings of 20-b, in 8 parts. **grid:** the 72 strengths of 21-b, in 5 parts. ArcFace, aligned crop, plain and linear head. **controls:** bgonly_q60 and blackbox_q60 of 30-c.
- **Primaries 1 to 5** exactly as in the header of `scripts/analyze_30d.py`, fixed with this entry. For primary 1 the result of one such setting (70 % blur) is known from 30-c.
- Expected beforehand (written now so it cannot be fitted later): (1) they keep faces detectable; (2) carries over at 29 px, open at native size; (3) no clear advantage any more; (4) more than on the crops, open against 0.50; (5) yes.

## 2026-12-30 — results of 2026-12-30-d (`scripts/analyze_30d.py`)
- All 28 jobs complete.
- **Registered primary 1, both sizes: "settings tuned on photos keep faces detectable on full video frames".** U 0.924 (native, the 20 face-relative settings; 0.772 over all 47) and 0.979 (29 px, 39 settings). On the crops the same settings had 0.041 and 0.030.
- **Registered primary 2, both sizes: the order of the settings carries over**, rho 0.903 / 0.901 (17-c on the crops: 0.59 / 0.85).
- **Registered primary 3, both sizes: no claim.** Tuning on the camera beats tuning on LFW in 100 % / 99 % of the splits but by +0.073 / +0.063, under the bar of 0.10.
- **Registered primary 4, both sizes: "on video a useful blur or pixelation setting under the cap exists"** for the linear head: U 0.884 at 0.088 and 0.982 at 0.089 on unseen people.
- **Registered primary 5, both sizes: no claim.** Background alone 0.034 / 0.029, under half of the 0.103 / 0.087 under a 25 % mask; removing the hair as well (60 % margin) gives the same 0.035 / 0.029. So most of what a wide view gains comes from the ring between 25 % and 60 % around the face: hair, ears, chin, collar.
- **So three statements of the paper, based on the 96 x 96 crops, are withdrawn:** tuned settings lose detectability on video, tuning on the camera is needed, nothing useful under the cap is left on video.
- No API cost.

## 2026-12-30-e — free: the restoring attacker on full video frames
Pre-registered before the run (analysis code `scripts/analyze_30e.py`). No LLM jobs. Method `r30e`, one setting per job.
- Why: 30-d's primary 4 holds for the linear head. On photos every such setting falls to the restoring attacker.
- Settings as listed in `experiments/run_one.sh`. **Primaries 1 and 2** exactly as in the header of `scripts/analyze_30e.py`, fixed with this entry.
- Expected beforehand (written now so it cannot be fitted later): (1) open at native size, a survivor at 29 px, because restoration is trained on photos and gained less on video; (2) yes, since the wide view named about 0.2 under every mask.

## 2026-12-30 — results of 2026-12-30-e (`scripts/analyze_30e.py`)
- All 19 jobs complete.
- **Registered primary 1.** Native size (80 px): "none does", lowest 0.167 of the frames (100 % blur, from 0.009 before restoration). 29 px: "a blur or pixelation setting stays useful under the cap on this video, as far as the face goes", 9 of the 10 tested, for example 110 % blur with U 0.910 at 0.061 (tracks 0.130) and 120 % blur with U 0.801 at 0.028.
- **Registered primary 2 (29 px): "what surrounds the face names people above the cap under each of them"**, lowest 0.177.
- The settings were chosen on the same 25 people. No fine-tuned attacker was run on video.
- No API cost.

## 2026-12-30 — correction to the results of 2026-12-30-a: two detectors were left out
- `analyze_30a.py` printed the re-detection rates of RetinaFace and Haar cascades, which its header had promised to report "whatever they show". The entry above and the paper gave them for the average face, where all detectors agree, and not for the blur and the pixelation, where they do not. Mock review 2026-12-30d found this.
- YuNet / RetinaFace / Haar. 70 % blur: 0.904 / 0.331 / 0.618 (96 px), 0.885 / 0.112 / 0.232 (29 px). 7 blocks: 0.005 / 0.000 / 0.618 and 0.803 / 0.000 / 0.413. Average face, 8 px: 0.994 / 0.998 / 0.999 and 0.994 / 0.997 / 0.984.
- So "detectable" in every earlier entry means detectable by YuNet at threshold 0.45.

## 2026-12-30-f — free: three detectors, the rest of the grid restored, the fine-tuned attacker on video (mock review 2026-12-30d)
Pre-registered before the run (analysis code `scripts/analyze_30f.py`; new options run end to end on synthetic data). No LLM jobs. Method `r30f`.
- **Detectors:** YuNet, RetinaFace (InsightFace det_10g) and Haar cascades on all 72 grid settings at both sizes and on the settings of the paper's video table. Hits are stored per photo.
- **Restorer:** every grid setting that the linear head leaves at 10 % or less and that was not restored yet, 20 at 96 px and 17 at 29 px, aligned on the box. After this run no statement about the grid depends on which detector chose the settings.
- **Fine-tuned ArcFace on video:** trained on all LFW people at 29 px, for the three survivors of 30-e named in the script.
- **Galleries:** accuracy among the 25 portal people alone, and how often the first guess is any portal person.
- **Primaries 1 to 4** exactly as in the header of `scripts/analyze_30f.py`, fixed with this entry. Known beforehand: the two settings above.
- Expected beforehand (written now so it cannot be fitted later): (1) no useful setting at 96 px for YuNet and RetinaFace, open for Haar, none at 29 px; (2) yes; (3) open; (4) open.

## 2026-12-30 — results of 2026-12-30-f (`scripts/analyze_30f.py`)
- All 54 jobs finished. The detector pass stopped at its time limit before six settings (96 px: pixelate_r5_p15, gaussian_r110_p15, gaussian_r90_p15, pixelate_r9_p15; 29 px: pixelate_r5_p15, pixelate_r9_p15), so **primary 1 is not evaluated yet**; run 2026-12-30-g adds them under the same rule.
- Every grid setting that the linear head leaves at 10 % or less has now been restored (33 at 96 px, 29 at 29 px). At or below 10 % remain: 96 px: 5 blocks pads 0 and 8, 4 blocks pad 15, at most 0.30 detectable by any detector; 29 px: 4 blocks pads 8 and 15, 5 blocks pad 8, 120 % blur pad 8, at most 0.42 (YuNet) and 0.11 (others).
- **Registered primary 2 (full video frames, average head):** native size "accepted by all three detectors" (1.000 / 1.000 / 0.946; clear faces 1.000 / 1.000 / 0.943). 29 px: no claim (1.000 / 1.000 / 0.781).
- **Registered primary 3 (29 px, the three survivors): "for none"** do all three detectors find half of the faces. RetinaFace 0.201, 0.083, 0.003; Haar 0.013, 0.008, 0.120.
- **Registered primary 4: "they also hold against the fine-tuned ArcFace"** (0.044, 0.036, 0.018).
- Galleries (average head, ResNet-50 on 3 face widths): full gallery 0.153 / 0.113 with the head fitted on all LFW people, 25 portal people alone 0.396 / 0.361 (chance 0.04), black mask of the same size 0.377 / 0.333. First guess is a portal person in 0.31 / 0.24 of the frames.
- The equal Haar counts for the 70 % blur and 7 blocks (2,075 of 3,360) are a coincidence: the two agree on 71 % of the photos.
- No API cost.

## 2026-12-30-g — free: the six settings missing in 30-f
Same script, same rule (primary 1 of 30-f). No new hypothesis.

## 2026-12-30 — results of 2026-12-30-g, and primary 1 of 2026-12-30-f
- Both jobs complete; all 72 settings now have three detectors at both sizes.
- **Registered primary 1 of 30-f, both sizes, all three detectors: "no setting of the grid is useful under the cap for this detector".** Settings with U >= 0.50: 29 / 11 / 37 (96 px; YuNet / RetinaFace / Haar) and 49 / 7 / 14 (29 px). Lowest strongest-attack rate among them: 0.134 / 0.316 / 0.165 and 0.122 / 0.393 / 0.283.
- No API cost.

## 2026-12-30 — second correction to the results of 2026-12-30-a: H.264 at rate factor 33 was left out
- The header of `analyze_30a.py` promised rate factor 33 "whatever they show". The entry above and the paper gave rate factor 23 only. Mock review 2026-12-30e found this. All such promises in the analysis scripts were then compared with the log and the paper; this was the only one left whose result limits a claim.
- Rate factor 33, restoring attacker (before -> after; U by YuNet). 29 px: 70 % blur 0.077 -> 0.081 (U 0.690), 7 blocks 0.077 -> 0.177 (0.795), 6 blocks 0.027 -> 0.085 (0.593). 96 px: 0.196 -> 0.234 (0.859), 0.025 -> 0.187 (0.028), 0.016 -> 0.122 (0.004).
- So on 29 px faces two settings are useful under the cap after strong H.264, as far as 30-a went. The claim "no setting of the grid" holds for uncompressed frames.
- Also not said in the paper: in the gallery of the 25 portal people alone (30-f), the linear head names 0.196, 0.139 and 0.099 of the frames under the three survivors of 30-e. The press photos absorb most first guesses.

## 2026-12-30-h — free: H.264 completed, the setting nearest the bar, the portal people alone (mock review 2026-12-30e)
Pre-registered before the run (analysis code `scripts/analyze_30h.py`; new options run end to end on synthetic data). No LLM jobs. Method `r30h`.
- H.264 at rate factors 23 and 33 with the crop aligned on the box and three detectors, both sizes; ArcFace fine-tuned on frames at rate factor 33 for the two passing settings (29 px); clear faces at rate factor 33; the 85 % blur with padding 15, which decided primary 1 of 30-f without having been restored; the video survivors, three strong blurs at 80 px and the average head, restored, in the gallery of the 25 people alone.
- **Primaries 1 to 3** exactly as in the header of `scripts/analyze_30h.py`, fixed with this entry. Known beforehand: the 30-a and 30-f numbers above.
- Expected beforehand (written now so it cannot be fitted later): (1) open, near the bar; (2) over the cap; (3) over the cap for the two blurs, open for 5 blocks.

## 2026-12-30 — results of 2026-12-30-h
All jobs complete (28 files).
- **Registered primary 1 (29 px, rate factor 33):** 70 % blur "useful under the cap after strong H.264" (U 0.689 by YuNet, strongest 0.0929, the fine-tuned ArcFace); 6 blocks "no claim" (U 0.593, 0.1083, restoring). The first is within sampling error of the bar (156 of 1,680). RetinaFace and Haar cascades find 0.114 / 0.114 and 0.002 / 0.249 of these faces, so it holds for YuNet alone.
- **Registered primary 2: "over the cap" at both sizes.** 85 % blur, padding 15: 0.290 / 0.271 after restoration (linear head alone 0.134 / 0.122). The lowest rate in the grid with U >= 0.50 is now 0.148 / 0.130, both linear head only, so a floor.
- **Registered primary 3: "among the 25 people alone the survivors are over the cap"** (0.287, 0.166, 0.260 for 110 %, 120 %, 5 blocks; chance 0.04; 0.059, 0.028, 0.041 in the full gallery).
- Rate factor 23, aligned crop, before -> after: 96 px 0.271 -> 0.363, 0.137 -> 0.325, 0.083 -> 0.220 (70 %, 7, 6 blocks); 29 px 0.176 -> 0.196, 0.073 -> 0.305, 0.030 -> 0.169. Rate factor 33: 0.204 -> 0.247, 0.105 -> 0.303, 0.068 -> 0.207; 0.078 -> 0.079, 0.084 -> 0.184, 0.034 -> 0.108.
- Clear faces at rate factor 33: 0.988 / 0.932. Average head among the 25 alone: at most 0.070 / 0.047.
- Expectations: (1) near the bar as expected, (2) as expected, (3) over the cap for 5 blocks too.
- No API cost.

## 2026-12-30-i — free: aligned crops where the older crop decided a cap, and tracking and counting (mock review 2026-12-30f)
Pre-registered before the run (analysis code `scripts/analyze_30i.py`; the new script and options were run on made-up video with stand-in detectors). No LLM jobs. Method `r30i`.
- The fine-tuned ArcFace with the crop aligned on the box, H.264 rate factor 33, 29 px (70 % blur, 6 blocks); the three 5-block settings that counted as "at or below 10 %" with the older crop, restored with the aligned crop.
- `eval_tracking.py`: face tracks (YuNet, RetinaFace) and person tracks (YOLOX-S) on the 12 full-frame sequences of ChokePoint P1E, every second frame, at 80 and 29 px, for clear faces, the average head, the black mask, two blurs and two pixelations. Tracker settings were fixed on made-up boxes and not on the data.
- **Primaries 1 to 4** exactly as in the header of `scripts/analyze_30i.py`, fixed with this entry. Known beforehand: 9.3 % (primary 1, older crop); 7.4, 5.8 % at 96 px (older crop) and 12.1 / 12.4 % for 5 blocks with 15 px padding, aligned (primary 2); detection rates on single frames (primary 3); person boxes 62 % on WIDER FACE under the black mask (primary 4).
- Expected beforehand (written now so it cannot be fitted later): (1) no claim, just above the cap; (2) over the cap at 96 px, open at 29 px; (3) keeps working for both detectors at 80 px; (4) holds at 80 px, because these people are seen nearly whole.

## 2026-12-30 — results of 2026-12-30-i
All jobs complete (20 files, one of them empty by design); 12 sequences, 299 passages of 25 people.
- **Registered primary 1: "no claim".** 70 % blur, rate factor 33, 29 px: 0.1006 for the ArcFace fine-tuned on aligned crops (0.0929 with the older crop). The "useful" verdict of 30-h (its primary 1) does not stand. 6 blocks: 0.0586 fine-tuned aligned, strongest still 0.1083 (restoring).
- **Registered primary 2:** 5 blocks at 96 px "over the cap" with padding 0 (0.266) and 8 (0.155); at 29 px with padding 8 "no claim" (0.107, U 0.422). Four grid settings stay at or below 10 %, not seven.
- **Registered primary 3: "face tracking keeps working" for both detectors at both sizes.** Average head, coverage 0.999 in all four cases (clear 0.996 to 1.000), count error 0.060 to 0.074 (clear 0.043 to 0.057). Black mask 0.000 / 0.032 (80 px, YuNet / RetinaFace) and 0.000 / 0.020 (29 px).
- **Registered primary 4: fails at both sizes** ("counting people needs no face"). Black mask, person tracks: coverage 0.167 / 0.184 against 0.999 / 0.997. The count hardly moves (431 against 419 tracks at 80 px, 440 against 432 at 29 px; count error +0.060 / +0.073). Coverage asks that the box holds the point between the eyes, so a person box that ends below the masked head counts as a miss. Average head 0.969 / 0.950.
- The person tracker counts too many on clear video already (419 tracks for 299 passages).
- Expectations: (1) as expected; (2) as expected; (3) as expected; (4) wrong.
- No API cost.

## 2026-12-30 — addition to the results of 2026-12-30-i, and tracks of 2026-12-30-c (mock review 2026-12-30g)
- The header of `analyze_30i.py` promised the one-track shares; the entry above left them out. Clear / average head / 70 % blur / black (80 px; 29 px): YuNet 0.997 / 0.993 / 0.977 / 0.000; 0.997 / 0.997 / 0.997 / 0.000. RetinaFace 0.997 / 0.997 / 0.993 / 0.080; 0.997 / 0.997 / 0.987 / 0.050. Persons 0.987 / 0.987 / 0.926 / 0.622; 0.987 / 0.983 / 0.933 / 0.619.
- Also promised, rate factor 33, 29 px, fine-tuned (aligned) or restoring: 0.142 (70 % blur), 0.144 (6 blocks).
- Wide view per track (30-c, 30-e): average head 0.267 / 0.223, black mask 0.293 / 0.238.
- The scene holds 0.47 annotated people per used frame (6,668 in 14,241), so tracking among several people is not tested.

## 2026-12-31-a — free: published models as attackers and as an anonymizer (mock review 2026-12-30h)
Pre-registered before the run (analysis code `scripts/analyze_31a.py`; the new scripts were run on made-up images, OSNet and DeepPrivacy2 with random weights). No LLM jobs. Method `r31a`.
- Until now every attack network was a face recognizer, an ImageNet network or ours, and no learned anonymizer was tested. Three published models, used as their authors ship them, at pinned commits (`scripts/fetch_third_party.sh`): OSNet and OSNet-AIN trained on MSMT17 (person re-identification), GFPGAN v1.4 (blind face restoration), DeepPrivacy2 with its FDF256 face generator at the command-line default (truncation 0). Their code and weights are not copied into this repository. Weight files are loaded only if they hold nothing but tensors. The job has neither the API key nor git credentials.
- OSNet on ChokePoint: probe = a track, gallery = the clear tracks of all 25 people in the other sequences of the same day. This is a stronger adversary than a still photo: he holds other footage with the same clothes.
- **Primaries 1 to 5** exactly as in the header of `scripts/analyze_31a.py`, fixed with this entry. Known beforehand: the wide-view rates of ArcFace and ResNet-50 (30-c), our restorer's 52.5 and 47.5 % (30-a), tracking under the average head (30-i). Nothing is known about the three models on these data.
- Expected beforehand (written now so it cannot be fitted later): (1) does not hide, at both sizes; (2) no difference; (3) the published restorer is weaker, because the blur is far outside what it was trained on; (4) useful under the cap at 96 px, open at 29 px; (5) keeps working.

## 2026-12-31-b — free: the DeepPrivacy2 jobs of 2026-12-31-a again
All ten DeepPrivacy2 jobs of 31-a stopped before any image was processed: the host named in the authors' configuration no longer resolves. The same file (same MD5 as in their configuration) is in the first author's own Hugging Face space. Nothing else changes: same settings, same script, primaries 4 and 5 of `scripts/analyze_31a.py` as registered. No result of 31-a was seen when this was written.

## 2026-12-31 — results of 2026-12-31-a (without DeepPrivacy2, which runs in 31-b)
- **Registered primary 1: "the average head does not hide who a person is from a person re-identification network"** at both sizes: OSNet-AIN names 0.927 / 0.937 of 300 tracks among 25 people (intervals 0.82 to 1.00 and 0.84 to 1.00), clear 1.000. With the gallery masked the same way 1.000 / 1.000. Another camera as well: 0.937 / 0.930.
- **Registered primary 2: "it matters"** at both sizes: black mask 0.657 / 0.643 with a clear gallery. With a gallery masked the same way it is 1.000 / 1.000 too, so black mask or average head makes no difference to an adversary who masks his own footage.
- ResNet-50 (ImageNet) reaches 0.903 / 0.803 (average head) and 0.937 / 0.840 (black) in this setting, 1.000 / 0.993 and 0.997 / 0.993 matched. So the 21 / 18 % of 30-c came from its gallery (one still photo per person), not from the network.
- Control: head and shoulder column erased (`bgonly_q60`) 0.057 / 0.040 with a clear gallery, but 0.817 / 0.767 with a masked one (other camera 0.500 / 0.420). The erased column leaves its rims in the crop. The matched rates are therefore not from head and body alone.
- LFW photos: OSNet is weaker than ResNet-50: clear 0.177 / 0.172, average head 0.093 / 0.082, black 0.079 / 0.080.
- **Registered primary 3: "the published restorer is the weaker attack"** at both sizes. 29 px 0.055 against 0.475 (complete); 96 px 0.015 against 0.422, one way, the time limit cut the second photos. GFPGAN is worse than no restoration for all four settings (70 % blur, plain, 0.116 -> 0.015 and 0.076 -> 0.010).
- Expectations: (1) as expected, (2) wrong, (3) as expected, but far weaker than expected; see 31-c.

## 2026-12-31-c — free: is GFPGAN used correctly?
Pre-registered before the run (`scripts/analyze_31c.py`, primary in its header). GFPGAN on clear faces and on blurs of 20 and 30 % of the face width, same script. If it does not keep identity on clear faces, its rates in 31-a are not reported as an attack. Expected: it keeps 80 % or more at 96 px, clearly less at 29 px.

## 2026-12-31 — results of 2026-12-31-b (DeepPrivacy2), three pieces missing
- **Registered primary 4, 29 px: "not useful".** U 0.996 (RetinaFace 0.995, Haar 0.866), strongest face attack 0.230 (linear head after our restorer; 0.215 without; plain matching 0.064). 96 px: cut by the time limit after 7,429 faces were anonymized; again in 31-d.
- **Registered primary 5:** 11 of 12 sequences each, the last ones again in 31-d. So far coverage 0.996 to 0.999, count error at most 0.058.
- OSNet-AIN on video 1.000 / 1.000 (clear gallery), other camera 0.997 / 1.000.
- Wide view on photos, linear head, ArcFace, two face widths: 0.356 / 0.292; ResNet-50 at most 0.154 / 0.150; OSNet 0.163 at 96 px. The generator replaces the pixels in the face box only, so what surrounds the box stays, as with the black mask without a margin.
- Expectation (4) was wrong at 29 px.

## 2026-12-31-d — free: those three pieces
Same settings and rules as 31-a (primaries 4 at 96 px and 5). Only the speed changes: DeepPrivacy2 runs in four processes. Known beforehand: the 29 px result and 11 of 12 sequences.

## 2026-12-31-e — free: takes the place of 31-d, and DeepPrivacy2 with a margin
31-d had not started when this was written; its three pieces run here unchanged (repeats 0 and 1). New: DeepPrivacy2 on a face box grown by 25 % of the face width (`dp2face_q25`), the margin at which our average head left nothing.
- **Primary** in the header of `scripts/analyze_31e.py`, fixed with this entry. Known beforehand: DeepPrivacy2 without a margin at 29 px (0.230); the average head without a margin (0.139 / 0.066 for the linear head), so DeepPrivacy2 leaks more than a fixed picture over the same box.
- Expected beforehand: useful under the cap with the margin at both sizes.
- **Change before any job of 31-e started.** The scheduled runner had picked up 31-d after all, so 31-d runs its three pieces and 31-e does not repeat them. 31-e takes instead the two 29 px GFPGAN jobs that failed in 31-c. The primary is untouched.

## 2026-12-31 — results of 2026-12-31-c (`scripts/analyze_31c.py`)
- Primary: after GFPGAN 98.7 % of clear 96 px faces are still named (98.8 % before) -> **"the restorer is used correctly, and the blurs of 31-a are outside its range"**. Clear 29 px faces: 95.0 % (98.3 %).
- 96 px, plain comparison, before / after: 20 % blur 98.3 / 88.1 %, 30 % blur 93.6 / 51.6 %. It takes identity away from light blur too.
- The 20 and 30 % blurs at 29 px failed: the job lacked the average landmarks that are needed where no face is found. They run again in 31-e.

## 2026-12-31 — results of 2026-12-31-d (`scripts/analyze_31a.py`)
- Primary 5 on all 12 sequences, 80 and 29 px, YuNet and RetinaFace: **"face tracking keeps working"** under DeepPrivacy2 (29 px: coverage 0.996 / 0.998, count error 0.057 / 0.043, the same as on clear video within 0.005). As expected.
- Primary 4 at 96 px is still open. The four worker processes started by `eval_restorer.py` hung, the main process gave up after 30 minutes without a face, and the job stood still until the limit. It was not slow, as we first thought.

## 2026-12-31-f — free: the DeepPrivacy2 face attacks again
Same settings and rules as 31-a (primary 4 at 96 px) and 31-e (its primary). Only the way the faces are made changes: four separate programs write them to disk and the attack starts when all are there. On made-up data the results equal those of the old path. Registered while the 31-e jobs that use the old path still ran; if one of them finishes after all, both results are reported.
- **Control added before the run started (mock review 2026-12-31, R1 Q1):** why does OSNet-AIN name more people under the average head than under a black box (31-a, primary 2)? Same box in the mean colour of the average head (`flatbox_q25`), nothing drawn. Primary in the header of `scripts/analyze_31f.py`. Expected beforehand: the flat box lies near the average head, because black is what the network has never seen on a person.

## 2027-01-01 — results of 2026-12-31-e and 2026-12-31-f
- **31-e, wide view under DeepPrivacy2 with a margin of 25 %:** ArcFace at two face widths 2.1 / 2.2 % (96 / 29 px; 35.6 / 29.2 % without the margin); best wide attack 10.9 / 10.4 % (ResNet-50), as under the average head (10.4 / 8.9 %).
- **31-e, GFPGAN at 29 px** (jobs that failed in 31-c), plain, before / after: 20 % blur 94.4 / 35.5 %, 30 % blur 85.8 / 17.3 %. Worse than no restoration again.
- **31-f, flat box** (`scripts/analyze_31f.py`), OSNet-AIN, clear gallery: average head 92.7 / 93.7 %, black 65.7 / 64.3 %, flat box 86.7 / 85.0 % (80 / 29 px). Primary: **"both or neither: no claim"** at both sizes. Most of the gap to black is colour (21 of 27 and 21 of 29 points), the rest is the drawn head. ResNet-50: flat 94.3 / 94.0 %, black 93.7 / 84.0 %, average head 90.3 / 80.3 %, so the order depends on the network. 96 to 100 % with a matched gallery. Expected "near the average head"; nearly so.
- **The DeepPrivacy2 face attacks** of 31-e hung like 31-d. Those of 31-f ran and were cut in the 8th of 15 training epochs: making 7,400 faces takes two and a half hours, four programs or one. No rate was stored. The logs show one number, the linear head fitted with the one-photo people added, without restoration, at 96 px: 34.3 % without a margin and 1.8 % with one.

## 2026-12-31-g — free: the three face attacks with a longer time limit
Same settings and rules as 31-f (repeats 0 and 1). The job limit on this branch is 340 minutes instead of 180, and the rates without restoration are stored before the training starts. Known beforehand: the two numbers above.

## 2027-01-01 — results of 2026-12-31-g (`scripts/analyze_31a.py`, `scripts/analyze_31e.py`)
- **Primary 4 of 31-a at 96 px:** DeepPrivacy2 on the face box: YuNet 99.7 %, strongest face attack 31.9 % (linear head after restoration; 30.7 % unrestored; plain 5.3 %) -> **"not useful"**, as at 29 px (23.0 %). Expected useful at 96 px: wrong.
- **Primary of 31-e:** with a margin of 25 %: U 0.913 / 0.796, strongest face attack 1.9 / 1.6 % (96 / 29 px) -> **"useful under the cap with a margin"** at both sizes, as expected. Other detectors: RetinaFace 73.8 / 64.8 %, Haar 37.4 / 8.2 %, so the claim holds for YuNet and RetinaFace and not for Haar cascades.
- All jobs complete. This closes the 31-a series.

## 2027-01-01-a — free: the second ChokePoint portal, and the fine-tuned attacker on DeepPrivacy2 (mock review 2027-01-01a)
All video results so far come from 25 people at one portal (P1E). P2E has other cameras, light and background, 29 people, and was recorded a month later; most people are in both. This is a replication with the same scripts, settings and bars, plus one new question: does a person re-identification network still name people from footage that is a month old? Nothing from portal 2 has been looked at before (the probe of 17-a only listed file names).
- Six primaries in the header of `scripts/analyze_0101a.py`, fixed with this entry, before the run. The two small-face settings of primary 4 were chosen on P1E.
- Expected beforehand (written now so it cannot be fitted later): (1) does not hide; (2) open: clothes will have changed, so well below the same-day rate; (3) useful; (4) open at the cap for the 110 % blur, 5 blocks more likely to stay; (5) keeps working; (6) stays under the cap with the margin, far over it without.

## 2027-01-01 — results of 2027-01-01-a (`scripts/analyze_0101a.py`)
Portal 2: 988 probes wanted, 893 with the annotated face found by YuNet on the clear frame (95 lost; none at portal 1), 29 people, 311 tracks, 55 px median face (80 at portal 1).
- **Primary 1:** OSNet-AIN under the average head, same day 81.0 / 81.0 % -> **"does not hide the person there either"**. Black 55.9 / 56.6, 70 % blur 92.9 / 87.5, head and body black 8.4 / 8.4 (68.8 / 67.5 matched), unmasked 97.1 / 97.1. As expected.
- **Primary 2 (a month apart, 25 people):** unmasked 32.5 / 36.1 % -> **"ceiling too low, no claim"**. Average head 18.2 / 16.4, black 7.7 / 11.3 %, chance 4 %. The network follows clothes: without a mask it already loses two thirds of the tracks.
- **Primary 3:** average head, YuNet 100 / 100 %, face attack 0.2 / 1.4 % -> **"useful under the cap on the second portal"**. Wide view at most 8.7 / 10.4 % of frames, 11.9 / 12.2 % of tracks.
- **Primary 4 (29 px):** 110 % blur U 0.423, 3.4 %; 5 blocks U 0.722, 1.8 % -> **"they do not" carry over**: the blur keeps too few faces. 5 blocks alone pass for YuNet and fail for RetinaFace (0.7 %) and Haar (3.6 %).
- **Primary 5:** 55 px both detectors **"face tracking keeps working"**; 29 px RetinaFace yes, **YuNet "it does not"**: count error 0.453 against 0.248 on clear video, with coverage 1.00 against 0.996. 481 tracks against 414 on clear video and 332 annotated. Expected "keeps working": wrong at 29 px for YuNet.
- **Primary 6:** ArcFace fine-tuned on DeepPrivacy2 with the margin 2.7 / 2.7 % -> **"stays under the cap"** (96 px: the time limit cut the training epochs). Without the margin 50.8 / 35.4 %, more than any earlier attack on it (31.9 / 23.0 %).
- 70 % blur on portal 2: 22.2 / 16.4 % of frames, 34.2 / 26.6 % of tracks (56.4 / 44.9 and 80.7 / 66.0 at portal 1).
- **Left out above and found by mock review 2027-01-01b:** a month apart, if the adversary masks his old footage the same way, OSNet-AIN names 19.3 / 20.1 % under the average head, 23.4 / 24.1 % under black, 20.8 / 16.1 % under the 70 % blur and 5.5 / 4.4 % with head and body black (best of three networks 25.5 / 26.3, 29.2 / 24.1, 26.6 / 24.8, 8.0 / 10.2 %). Masking like the anonymizer helps against black here too.

## 2027-01-01-b — free: restoring and fine-tuning together, and the whole person covered (mock review 2027-01-01b)
1. So far an attacker either restored the face or fine-tuned the recognizer. Now ArcFace is fine-tuned on restored crops (`@restored`; both networks train on people who are not tested).
2. The paper advises covering the whole person if the person matters, and tested only a column of head and body. Now every person a detector finds (torchvision Mask R-CNN, score 0.3, as DeepPrivacy2's threshold) is covered by a black silhouette, a black box, or a body generated by DeepPrivacy2 (the authors' generator without surface embeddings, because the other needs detectron2), on both portals, against the three networks and both galleries. No pixel of a covered person is used, so what is named afterwards comes from the shape, the background or from missed detections.
- Four primaries in the header of `scripts/analyze_0101b.py`, fixed with this entry, before the run. This time the rule takes the best of the three networks.
- Expected beforehand: (1) some gain, open whether 5 points; (2) under the cap; (3) hides, though a silhouette keeps height and build; (4) open, the head-and-body column left 69 to 86 %.

## 2027-01-01 — results of 2027-01-01-b (`scripts/analyze_0101b.py`)
- **Primary 1:** restoring plus fine-tuning names 63.2 / 57.1 % under the 70 % blur (96 / 29 px), +10.7 and +9.6 points over the strongest single attack -> **"the combination is the stronger attack"** at both sizes.
- **Primary 2:** average head with a margin of 25 %: 0.6 / 0.5 % -> **"stays under the cap"** (29 px: time limit, 13 of 15 epochs).
- Reported as promised: 4 blocks, padding 15: 11.1 / 10.1 % (96 px: 14 of 15 epochs); 4 blocks, padding 8, 96 px: 17.2 %; 120 % blur, 29 px: 12.8 %. All four are over 10 % now.
- **Primary 3, clear gallery of the same day, best of three networks, worst of four cells:** silhouette 6.7 %, box 4.3 % -> both **"hides the person from clear footage"**.
- **Primary 4, gallery covered the same way:** silhouette 57.0 % -> **"does not"**; box 7.7 % -> **"hides the person"**. Chance 3 to 4 %. A month apart: silhouette at most 7.7 (clear) and 16.7 % (covered), box at most 4.4 and 5.3 %.
- The person detector missed the person in at most 0.1 % of the frames. YOLOX still finds a person under 78 to 95 % of the silhouettes and under none of the boxes; YuNet finds no face (at most 0.2 %).
- **The body of DeepPrivacy2: not run.** The authors' address for the weights answers 410 (gone).
- Against the expectations: (1) gain, and more than 5 points; (2) as expected; (3) as expected; (4) was open.

## Corrections after mock review 2027-01-01c
- Wide view on unmasked P1E frames (30-c): ArcFace on three face widths names 89.2 / 87.3 % (80 / 29 px); the 45 / 34 % in the paper were the ImageNet network alone.
- Epochs in 2027-01-01-b: average head at 29 px stopped after 12 and 13 of 15 epochs (two folds), 4 blocks with padding 15 at 96 px after 12 and 14.
- Silhouette with a covered gallery and other cameras only: 27.0 / 27.7 % at portal 1, 29.9 / 26.7 % at portal 2 (57.0 / 49.7 and 41.5 / 38.9 % with all cameras). A month apart, probes of portal 1: 16.7 / 15.0 %.

## 2027-01-01-c — free: attackers trained on covered footage of other people (mock review 2027-01-01c)
The black box over the whole person was tested with frozen networks only, which is the kind of audit our own paper warns against. Now an attacker learns from the covered crops of half of the people, at both portals, and is tested on the other half: features whitened with the scatter of the training people (three networks), and OSNet-AIN fine-tuned in all layers (12 epochs). Same for the silhouette and the average head.
- Two primaries in the header of `scripts/analyze_0101c.py`, fixed with this entry, before the run.
- Expected beforehand: (1) the box still hides, perhaps with a few points more, since its size and the background remain; (2) open. There are only 12 to 15 training people, so a gain would be a lower bound and no gain would say little.

## 2027-01-01-d — free: 2027-01-01-c again
Every job of 2027-01-01-c stopped at the download of ChokePoint (Zenodo answered 500 and 429), before any measurement, so nothing has been seen. Same settings, rules and expectations. Now four jobs instead of twelve, each with the three covers, and started one after the other so that we do not overload the host.

## 2027-01-02 — results of 2027-01-01-d (`scripts/analyze_0101c.py`)
Four cells: portals 1 and 2, native and small size. Gallery covered the same way, same day, all cameras. All trainings ran their 12 epochs.
- **Primary 1:** box, best of all attackers 9.3 / 5.5 (small) and 11.0 / 4.8 % (native), worst 11.0 % (interval 4.7 to 19.0) -> **"the box hides the person from a trained attacker too"**. Best frozen network 3.9 to 7.7 %, chance 3 to 4 %.
- **Primary 2:** silhouette, best trained 76.7 / 61.4 and 79.3 / 60.8 % against best frozen 49.7 / 38.9 and 57.0 / 41.5 %, mean gain +22.8 points -> **"training makes the silhouette worse"**. Best is the fine-tuned OSNet-AIN each time. Other cameras only: 58.0 / 55.0 and 57.3 / 58.8 % against 27 to 30 %.
- Clear gallery, best trained: silhouette at most 7.0 %, box at most 8.7 %. Average head: 99.0 / 93.2 and 99.7 / 94.5 %; covered gallery 100 / 97.7 and 100 / 97.4 %.
- The fine-tuned network fits only 8 to 11 % of its own boxed training crops and 82 to 90 % of the silhouettes, so there is little in a box to learn from, at least with 12 to 15 people.
- Against the expectations: (1) as expected; (2) was open.
- Rounding corrected in the paper: silhouette at portal 2, native size, frozen 41.48 %, printed as 42, now 41.
