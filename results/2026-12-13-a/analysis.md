# Analysis of run 2026-12-13-a (written 2026-12-13)

Confirmation of textgrad_compact against fair baselines and the no-gradient ablation.
10 evaluations after the shared initial config, 5 repeats, face scale 1.0 (median face 96 px) and
0.3 (29 px), 40 WiderFace images, aligned ArcFace attacker on 100 LFW ids, Claude Haiku 4.5, T = 0.7.
Methods: textgrad_compact (unchanged from run b), opro (one LLM call per step proposing the next
config from the same objective and history, no critique/gradient), random (coarse list, as in runs
a/b), random_matched and tpe (uniform random and Optuna TPE over exactly the ranges textgrad_compact
may write, `scripts/search_space.py`).

## Headline

Best privacy × utility per repeat (values; mean ± sd from `summary.md`; median; one-sided
Mann–Whitney U p-value for "textgrad_compact > method", n = 5 vs 5):

| scale | method | best P×U per repeat | mean ± sd | median | p |
|---|---|---|---|---|---|
| 1.0 | textgrad_compact | 0.703 0.234 0.681 0.703 0.662 | 0.596 ± 0.182 | 0.681 | — |
| 1.0 | opro | 0.655 ×5 | 0.655 ± 0.000 | 0.655 | 0.065 |
| 1.0 | random_matched | 0.633 0.214 0.300 0.589 0.651 | 0.477 ± 0.183 | 0.589 | 0.047 |
| 1.0 | tpe | 0.132 0.121 0.142 0.633 0.599 | 0.325 ± 0.238 | 0.142 | 0.018 |
| 1.0 | random | 0.540 0.322 0.488 0.286 0.573 | 0.442 ± 0.117 | 0.488 | 0.071 |
| 0.3 | textgrad_compact | 0.687 0.685 0.661 0.673 0.631 | 0.667 ± 0.020 | 0.673 | — |
| 0.3 | opro | 0.371 ×5 | 0.371 ± 0.000 | 0.371 | 0.004 |
| 0.3 | random_matched | 0.661 0.225 0.430 0.294 0.201 | 0.362 ± 0.169 | 0.294 | 0.008 |
| 0.3 | tpe | 0.073 0.346 0.127 0.661 0.138 | 0.309 ± 0.187 | 0.138 | 0.008 |
| 0.3 | random | 0.544 0.439 0.486 0.430 0.552 | 0.490 ± 0.051 | 0.486 | 0.004 |

**Verdict.**
- **29 px faces: clear win.** Every textgrad_compact repeat (worst 0.631) beats every random,
  OPRO and 4 of 5 random_matched/TPE repeats; p ≤ 0.008 against every baseline. Its
  privacy/utility frontier dominates all other methods (`analysis.png`, top right). The run-b
  confound (random could not reach the sweet spot) is gone: random_matched and TPE can, and reach
  0.661 once each, but only by luck in 1 of 5 repeats.
- **96 px faces: better median, not yet established.** 4 of 5 repeats reach 0.66–0.70, above every
  baseline repeat; one repeat failed (0.234, below). p = 0.047 vs random_matched, 0.07 vs random
  and OPRO. Plausible but not a claim yet.
- **The textual-gradient step matters at 29 px, not visibly at 96 px.** OPRO matched the loop at
  1.0 (0.655 every repeat, vs textgrad median 0.681) but locked onto Haar at 0.3 and never left
  (0.371 every repeat). OPRO is nearly deterministic at T = 0.7: its 5 repeats make the same first
  4–5 proposals, so its repeats are not independent samples.
- TPE is the weakest baseline: with 10 evaluations it has 3 random startup trials and 7 model-based
  ones, too few for the model to learn a space where most of the volume scores P×U ≈ 0. That is a
  property of the small budget, not a bug, but a reviewer will ask about larger budgets.
- Run b reproduces: textgrad_compact at 0.3 was 0.713 ± 0.023 (3 repeats) and is 0.667 ± 0.020
  here; at 1.0 0.679 ± 0.015 vs 0.596 ± 0.182 (the difference is the one failed repeat).

## Per-iteration behaviour

- **Parser bug (affects the LLM methods only).** When the LLM copies the format template literally —
  `Blur strength: N blocks across the face = 8` — `parse_config_to_detector_spec` finds no digit
  before "blocks across", falls back to pixelate block size 25 px, and that is what gets scored.
  Hit 10/50 OPRO evals (the first proposal of every OPRO repeat) and 4/50 textgrad_compact evals
  (x1 r0, r1, r4; x0.3 r1). Each turned an intended relative pixelation (4–10 blocks/face) into
  pixelate 25 px (utility 0). The history the LLM then sees reports the misread value, so the loop
  works around it, but one of ten evaluations is wasted. Baseline configs are written by
  `config_text` as `8 blocks across the face` and parse correctly, so the bug never favoured TextGrad.
  Fixed for the next run (see LOG).
- **The failed repeat (textgrad_compact x1 r1).** After the misread first step it stayed on RetinaFace
  pixelation with absolute blocks and walked 7–15 px: 7 px keeps utility (0.92) but leaks
  (privacy 0.12), 10 px already kills utility (0.09). The cliff sits between 8 and 9 px and the loop
  never tried gaussian blur at a useful strength (one gaussian at 20% of face width, far too weak).
  It also evaluated pixelate 8 px (padding 15) twice. A stuck-basin failure, not a parser or API failure.
- **Repeats.** textgrad_compact re-evaluated an earlier config 11 times in 100 evaluations
  (0–2 per job); OPRO 10 times (1–2 per job). Every repeat is a wasted evaluation.
- **Converged settings.** 96 px: gaussian 73 px (YuNet) or 70–76% of face width (YuNet/RetinaFace),
  P×U 0.66–0.70. 29 px: gaussian 65–80% of face width (YuNet/RetinaFace) in 3 repeats, gaussian
  23 px (RetinaFace) and 8 blocks/face (YuNet) in the others, P×U 0.63–0.69. Relative strength is
  what transfers across face size; run b's 29 px winners were absolute (pixelate 4–5 px, gaussian
  23–25 px), so there are at least two near-equal optima at 29 px.
- **Haar.** textgrad_compact used Haar in 0/100 evaluations; OPRO in 40/50 at 0.3 (it never left the
  Haar basin, whose recall 0.48 caps privacy below 0.5) and 0/50 at 1.0; random_matched 32/100,
  TPE 30/100, random 54/110.
- **Logs.** No errors, no budget-cap stops; all 50 jobs finished. Workflow run 49044842938,
  00:17–00:40 UTC.

## Cost

| method | jobs | LLM calls/job | USD/job | USD total |
|---|---|---|---|---|
| textgrad_compact | 10 | 30 | 0.121–0.132 | 1.258 |
| opro | 10 | 10 | 0.0107–0.0108 | 0.107 |
| random, random_matched, tpe | 30 | 0 | 0 | 0 |

Run total $1.365 (estimate was $1.6 realistic, $5.26 upper bound). Budget after this run:
$4.90 of $14 spent ($2.78 untracked + $2.12 tracked), $9.10 left.

## What this means for the next batch

1. Fix the parser for the `... = N` form and rerun everything (the fix touches the shared scoring
   path, so baselines are rerun in the same plan even though their configs parse identically).
2. A dedup rule for textgrad_compact: if a proposed config was already evaluated, tell the loop and
   ask again (up to 2 retries) instead of spending an evaluation on it. Same evaluation budget.
3. OPRO at T = 1.0 as well as 0.7, so the no-gradient ablation is not lost to low sampling diversity.
4. 96 px needs more repeats before the claim covers both scales.
