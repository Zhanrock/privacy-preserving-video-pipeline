# Analysis of run 2026-12-13-b (written 2026-12-14)

Parser fix for `... = N` strength lines, the dedup variant, OPRO at T = 1.0, every baseline rerun.
10 evaluations after the shared initial config, 5 repeats, face scale 1.0 (median face 96 px) and
0.3 (29 px), 40 WiderFace images, aligned ArcFace attacker on 100 LFW ids, Claude Haiku 4.5.
Workflow run 49108548949, all 70 jobs finished, no errors, no budget-cap stops.

## Headline

Best privacy × utility per repeat; mean ± sd (sd with ddof = 1, so slightly larger than
`summary.md`, which uses ddof = 0); median; one-sided Mann–Whitney U p for
"textgrad_compact_dedup > method" (p_D) and "textgrad_compact > method" (p_T), n = 5 vs 5.

| scale | method | best P×U per repeat | mean ± sd | median | p_D | p_T |
|---|---|---|---|---|---|---|
| 1.0 | textgrad_compact_dedup | 0.659 0.710 0.679 0.648 0.686 | 0.676 ± 0.024 | 0.679 | — | 0.95 |
| 1.0 | textgrad_compact | 0.661 0.650 0.643 0.630 0.676 | 0.652 ± 0.018 | 0.650 | 0.075 | — |
| 1.0 | opro (T 0.7) | 0.656 0.655 0.655 0.655 0.664 | 0.657 ± 0.004 | 0.655 | 0.10 | 0.80 |
| 1.0 | opro_t1 (T 1.0) | 0.655 0.667 0.655 0.655 0.655 | 0.657 ± 0.006 | 0.655 | 0.098 | 0.81 |
| 1.0 | random_matched | 0.632 0.214 0.299 0.589 0.651 | 0.477 ± 0.205 | 0.589 | 0.008 | 0.048 |
| 1.0 | tpe | 0.132 0.121 0.142 0.632 0.599 | 0.325 ± 0.266 | 0.142 | 0.004 | 0.008 |
| 1.0 | random (coarse) | 0.541 0.322 0.488 0.285 0.573 | 0.442 ± 0.130 | 0.488 | 0.004 | 0.004 |
| 0.3 | textgrad_compact_dedup | 0.650 0.711 0.761 0.658 0.711 | 0.698 ± 0.045 | 0.711 | — | 0.90 |
| 0.3 | textgrad_compact | 0.644 0.670 0.632 0.667 0.711 | 0.665 ± 0.031 | 0.667 | 0.15 | — |
| 0.3 | opro (T 0.7) | 0.627 0.658 0.621 0.658 0.627 | 0.638 ± 0.018 | 0.627 | 0.018 | 0.046 |
| 0.3 | opro_t1 (T 1.0) | 0.658 0.621 0.658 0.658 0.621 | 0.643 ± 0.020 | 0.658 | 0.028 | 0.10 |
| 0.3 | random_matched | 0.661 0.225 0.431 0.294 0.201 | 0.362 ± 0.189 | 0.294 | 0.018 | 0.016 |
| 0.3 | tpe | 0.072 0.346 0.127 0.661 0.138 | 0.269 ± 0.243 | 0.138 | 0.018 | 0.016 |
| 0.3 | random (coarse) | 0.545 0.439 0.486 0.431 0.552 | 0.490 ± 0.057 | 0.486 | 0.006 | 0.004 |

The three free baselines reproduce run 2026-12-13-a exactly (fixed seeds, configs parse the same
before and after the fix), as expected.

**Verdict.**
- **LLM-guided search beats every non-LLM search at both face sizes.** textgrad_compact_dedup beats
  random_matched, TPE and coarse random with p ≤ 0.018 at both scales (≤ 0.008 at 96 px); its worst
  repeat (0.648 / 0.650) is above the median of every free baseline. textgrad_compact without dedup
  does the same (p ≤ 0.048). **The 96 px failure of run 2026-12-13-a did not recur**: all 10 TextGrad
  repeats at 96 px reach 0.630–0.710.
- **The textual-gradient step vs a plain LLM proposer: a tie at 96 px, a modest edge at 29 px.**
  96 px: dedup 0.676 vs OPRO 0.657 (p ≈ 0.10), undecided. 29 px: dedup 0.698 vs OPRO 0.638
  (p = 0.018) and OPRO T 1.0 0.643 (p = 0.028); pooling both TextGrad variants (10 jobs, 0.682 ±
  0.041) against both OPRO variants (0.640 ± 0.018) gives p = 0.004. But see the next point: OPRO's
  repeats are not independent, so these p-values overstate the evidence.
- **OPRO is close to deterministic, even at T = 1.0.** On an identical prompt Haiku makes the same
  first proposal in 5/5 repeats at both temperatures, and only 2–4 distinct configurations at each
  later step (TextGrad: 5 distinct at every step). Its five repeats are effectively 1–3 trajectories,
  so its sd (0.004–0.020) is not a variance estimate. Temperature is passed to the API (checked
  `_make_claude_engine`); the model is just confident. The fair way to give it variance is to vary
  the starting configuration, not the temperature — the basis for the next batch.
- **Run 2026-12-13-a's "OPRO locks onto Haar at 29 px" was a parser artefact.** With the parser fixed
  OPRO used Haar in 0/100 evaluations here (40/50 at 0.3 in run a). Its first proposal in run a was
  the misread `N blocks across the face = 8`, scored as pixelate 25 px (utility 0), and the loop
  then retreated to Haar. So the run-a evidence that "the gradient step matters on small faces" is
  withdrawn; the remaining evidence is the modest 29 px edge above. **The paper text that says
  otherwise must change** (done on `paper/draft` this run).
- **Dedup vs no dedup: not distinguishable.** At 96 px the rule fired 2 times in 50 steps (3 of 5
  jobs never triggered it, so those jobs are the same algorithm as textgrad_compact); the 0.024 gap
  there is sampling noise. At 29 px it fired 10 times in 4 jobs and removed repeats (1/50 evals vs
  7/50), with a 0.033 higher mean (p = 0.15). It costs little ($0.03 more per job on average) and
  never hurts, so the next batch keeps it as the TextGrad method.

## Anytime behaviour (`analysis.png`, top row)

OPRO is the fastest early: mean best P×U after 5 evaluations 0.640 (96 px) and 0.633 (29 px), vs
0.548 / 0.473 for dedup and 0.455 / 0.585 for textgrad_compact. OPRO then stops improving; TextGrad
keeps climbing to evaluation 8–10. Evaluations needed to first reach P×U ≥ 0.6, per repeat:
OPRO 4–6 at both scales; textgrad_compact 1–9; dedup 1–8; random_matched reached it in 2/5 repeats
(96 px) and 1/5 (29 px); TPE in 1/5 at each; coarse random never. A reviewer will ask about larger
budgets: at 10 evaluations the TextGrad advantage over OPRO is in the last few steps.

## Per-iteration behaviour

- **Where the best points are.** 96 px: gaussian 70–80% of face width or 71–75 px kernels, YuNet in
  8/10 TextGrad repeats (RetinaFace in 2), padding 5–25. OPRO converges to YuNet gaussian 70–71 px,
  conf 0.41–0.55 in every repeat. 29 px: two near-equal optima, relative pixelation 7–8 blocks/face
  (YuNet or RetinaFace) and gaussian 23–25 px (RetinaFace); the single best point of the whole run,
  0.761, is YuNet, pixelate 7 blocks/face, padding 5, conf 0.3 (dedup x0.3 r2). OPRO converges to
  the pixelation optimum only (YuNet 7–7.2 blocks/face).
- **One more parser misread.** `Blur strength: N blocks across the face 6` (template copied with the
  value appended without `=`) was scored as pixelate 25 px in textgrad_compact x1 r0, step 3
  (utility 0). 1 of 200 LLM evaluations; it cost TextGrad an evaluation and never favoured it. The
  regex now accepts the form with or without `=` / `:` (next batch).
- **Repeats.** textgrad_compact re-evaluated an earlier config 11 times in 100 evaluations (as in
  run a); dedup 1; OPRO 5 and OPRO T 1.0 4 (all at 29 px).
- **Haar.** 0 evaluations for every LLM method; the free baselines' Haar counts are as in run a.
- **Logs.** No tracebacks, no `API budget for this job reached` stops.

## Cost

| method | jobs | USD/job | USD total |
|---|---|---|---|
| textgrad_compact | 10 | 0.123–0.135 | 1.282 |
| textgrad_compact_dedup | 10 | 0.124–0.208 (mean 0.143) | 1.431 |
| opro | 10 | 0.0108–0.0111 | 0.109 |
| opro_t1 | 10 | 0.0108–0.0111 | 0.109 |
| random, random_matched, tpe | 30 | 0 | 0 |

Run total $2.931 (estimate: $5.48 upper bound, ~$2.8 realistic). Dedup costs more when it re-asks
(x0.3 r2: 6 re-asks, $0.208). OPRO costs 1/13 of TextGrad per job.

Budget after this run: $7.83 of $12.50 spent ($2.78 untracked + $5.05 tracked over runs 12-b, 13-a,
13-b), $4.67 left.

## What this means for the next batch

1. Claim A holds as "an LLM-guided search loop beats random search and TPE at equal evaluation
   budget at both face sizes". Whether the *textual gradient* beats a plain LLM proposer is not
   settled, and OPRO's determinism makes the current comparison weak.
2. Vary the start: each repeat starts every method from the same seeded random configuration drawn
   from the shared space (repeat r → start seed 1000 + r; different r, different start). That gives
   OPRO real between-repeat variance, tests robustness to the start for every method, and doubles as
   five new repeats with new baseline seeds.
3. Give OPRO the same no-repeat rule (opro_dedup), so the gradient ablation is not confounded with
   dedup.
4. Fix the `blocks across the face N` parser form; baselines rerun in the same plan.
