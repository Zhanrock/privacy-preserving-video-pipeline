# Analysis of run 2026-12-12-b (written 2026-12-13)

textgrad_compact (5 knobs, P×U objective, full score history) vs budget-matched random search.
10 new evaluations after the shared initial config, 3 repeats, face scale 1.0 (median face 96 px)
and 0.3 (29 px), 40 WiderFace images, aligned ArcFace attacker on 100 LFW ids, Claude Haiku 4.5, T = 0.7.

## Headline (from summary.md)

| scale | method | best P×U | hypervolume |
|---|---|---|---|
| 1.0 | random | 0.450 ± 0.093 | 0.503 ± 0.091 |
| 1.0 | textgrad_compact | 0.679 ± 0.015 | 0.789 ± 0.009 |
| 0.3 | random | 0.490 ± 0.043 | 0.610 ± 0.113 |
| 0.3 | textgrad_compact | 0.713 ± 0.023 | 0.810 ± 0.010 |

The gap is about 2.5 sd of random's spread at 1.0 and 5 sd at 0.3, and the worst TextGrad repeat
beats the best random repeat at both scales (1.0: 0.661 vs 0.541; 0.3: 0.685 vs 0.545).
With 3 repeats that is suggestive, not established.

## Per-iteration behaviour (`analysis.png`: every evaluated point)

- **No parser misreads.** Every TextGrad output was the 5-line block; every detector_spec matches the
  config text it came from. The compact variable fixed run a's problem.
- **Never picks Haar.** 0/60 TextGrad evals use Haar (recall 0.48, which caps privacy near 0.48);
  random spent 14/30 evals per scale on Haar and 16/30 on configs with recall < 0.5
  (Haar, or RetinaFace at confidence 0.9, recall 0.12). The LLM's domain prior removes half of
  random's wasted budget before any feedback.
- **Searches a larger space than random.** 21/30 (1.0) and 20/30 (0.3) TextGrad evals use values not
  in random_search_baseline.py's list; 17 and 18 of them in blur strength alone. Random's list has no
  pixelate block below 8 px, gaussian kernels only 15/31/45/75/101/151 px and relative kernels only
  30/50/75/100% of face width. 5 of the 6 best TextGrad configs use a strength outside that list
  (gaussian 71 px, 70% of face width, 23 px ×2, pixelate 4 px). At 29 px faces the sweet spot
  (pixelate 4–5 px, gaussian 21–25 px) is unreachable for random. **So run b confounds search
  strategy with search space.** The 1.0 result is partly robust to this (repeat 2's best, RetinaFace
  conf 0.5 pad 20 gaussian 75% of face width = 0.676, is in random's list), the 0.3 result is not.
- **Wasted evaluations.** 8/60 TextGrad evals exactly repeat an earlier config (5 at 1.0, 3 at 0.3),
  despite "do not repeat" in the loss prompt. A few more are near-repeats that measure identically
  (gaussian 20 px vs 21 px: the kernel is made odd).
- **Overshoots, then settles.** Each run tries one or two extremes early (pixelate 25 px, 12 px:
  utility 0; gaussian 15–20 px: privacy < 0.45) and then walks the strength in small steps around the
  knee. Converged settings: gaussian 70–80% of face width or 67–75 px at 96 px faces; pixelate 4–5 px
  or gaussian 21–25 px at 29 px. Detector: RetinaFace in 4 runs, YuNet in 2; confidence 0.35–0.6;
  padding barely matters.
- **No log errors, no budget-cap stops.** All 12 jobs finished.

## Cost

30 LLM calls per job (3 per step: loss, gradient, update), ~63k input and ~12.5k output tokens,
$0.121–0.128 per job, $0.754 for the 6 jobs. Random search: $0.

## What this means for the next batch

1. A fair claim needs random search (and a model-based baseline, Optuna TPE) over **exactly the space
   the LLM may write**, not the coarse list. Keep the old random baseline too for continuity.
2. The textual-gradient step is untested: an OPRO-style single-call proposer with the same
   history and objective is the ablation (also ~3× cheaper per step).
3. 5 repeats at both scales to tighten the error bars.
These go into run 2026-12-13-a.
