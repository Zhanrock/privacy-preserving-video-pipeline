# Analysis of run 2026-12-15-a (written 2026-12-15)

Budget sweep: the 2026-12-14-b protocol at **20 evaluations** instead of 10. 10 repeats per face scale,
1.0 (median face 96 px) and 0.3 (29 px), 40 WiderFace images, aligned ArcFace attacker on 100 LFW ids,
Claude Haiku 4.5 at T = 0.7. Repeat r of every method starts from `search_space.start_point(2200 + r)`.
Methods unchanged: opro_dedup (LLM proposer), random_matched, tpe, lhs. Workflow run 49427478095, 80/80
jobs. No tracebacks, no budget-cap stops.

## Headline

Best privacy × utility (start included), mean ± sd (ddof = 1; `summary.md` uses ddof = 0), median;
p = one-sided Mann–Whitney U, opro_dedup greater; wins = starts where opro_dedup is strictly better.

| scale | method | after 10 evals | p | after 20 evals | median | p | wins /10 |
|---|---|---|---|---|---|---|---|
| 96 px | opro_dedup | 0.584 ± 0.160 | — | 0.584 ± 0.159 | 0.656 | — | — |
| 96 px | tpe | 0.461 ± 0.166 | 0.12 | **0.610 ± 0.077** | 0.637 | 0.26 | 6 |
| 96 px | random_matched | 0.355 ± 0.216 | 0.006 | 0.514 ± 0.170 | 0.558 | 0.070 | 7 |
| 96 px | lhs | (not a 10-point design) | | 0.551 ± 0.185 | 0.620 | 0.093 | 6 |
| 29 px | opro_dedup | 0.708 ± 0.038 | — | **0.709 ± 0.037** | 0.705 | — | — |
| 29 px | tpe | 0.517 ± 0.207 | 0.0006 | 0.607 ± 0.069 | 0.607 | 0.0007 | 8 |
| 29 px | random_matched | 0.526 ± 0.175 | 0.001 | 0.599 ± 0.132 | 0.644 | 0.004 | 7 |
| 29 px | lhs | (not a 10-point design) | | 0.595 ± 0.108 | 0.632 | 0.0007 | 9 |

Paired by start at 20 evals (one-sided Wilcoxon): 96 px vs TPE p = 0.46, random 0.024, lhs 0.25; 29 px vs
TPE 0.006, random 0.010, lhs 0.002. Hypervolume at 96 px: 0.730 (opro_dedup) vs 0.732 (TPE).

The random and TPE trials do not depend on the total budget, so the first 10 evaluations here are also 10
more repeats of the 10-evaluation protocol. Pooled over 14-a, 14-b and this run (25 repeats per scale):

| scale | opro_dedup | TPE | random_matched |
|---|---|---|---|
| 96 px | 0.613 ± 0.126 | 0.494 ± 0.153 (p 0.004) | 0.397 ± 0.207 (p < 0.0001) |
| 29 px | 0.704 ± 0.037 | 0.532 ± 0.138 (p < 0.0001) | 0.504 ± 0.190 (p < 0.0001) |

## Verdict

- **At 20 evaluations the proposer no longer beats the baselines at 96 px.** TPE has the higher mean (0.610 vs
  0.584); the difference is not significant in either direction (two-sided p = 0.52). No baseline is
  beaten at p < 0.05 unpaired.
- **At 29 px the lead holds at 20 evaluations** against all three (p ≤ 0.004).
- **At 10 evaluations the lead holds at both sizes** once repeats are pooled; on this run's 10 repeats alone the
  96 px comparison with TPE is not significant (p = 0.12).
- The supported claim is therefore **sample efficiency**: the proposer is near its final value after ~5 evaluations
  (0.56 / 0.70), and the baselines need 15–20 to get close at 96 px. "Better configurations at equal budget" is
  only true for small budgets or small faces.

## Why the proposer stops improving

1. **Family lock-in, 2 of 10 repeats at 96 px (r3 0.281, r4 0.284).** Both chose "N blocks across the face"
   pixelation at evaluation 1 and never left it: 20/20 evaluations each, walking 3–12 blocks. At 96 px that
   family tops out at P×U ≈ 0.28. Neither tried gaussian, the form all eight other repeats converged to. This is the
   failure of 14-b r4. Over 14-a, 14-b and this run it is **3 of 25 searches at 96 px and 0 of 25 at 29 px**,
   where the same family happens to be the good one. More budget does not cure it.
2. **Evaluations 11–20 are wasted.** Gain from the second ten evaluations: at most 0.005 in any of 20 jobs, against a
   mean of +0.148 / +0.090 for TPE. After ~6 evaluations it moves the strength by 1–2 px (or 0.05–0.1 blocks) and the
   confidence by 0.001–0.01 around its best point.
3. In the 8 good 96 px repeats it reaches 0.647–0.667; the best baseline points are 0.694 (lhs), 0.685 (random) and
   0.678 (TPE), all gaussian at 69–78 px-equivalent with **padding 24–30 px**. The proposer's 96 px
   padding stays within 2–18 px. Whether padding causes the extra 0.02–0.03 is not tested.

## Other checks

- Best settings as before: 96 px gaussian 65–73 px (YuNet or RetinaFace); 29 px 7–7.6 blocks across the face (8/10) or
  gaussian 23 px (2/10). Best point of the run 0.761 (29 px r7: YuNet, conf 0.45, pad 4, 7 blocks).
- Haar chosen: proposer 0/400; TPE 102/400, random 120/400, lhs 132/400.
- The no-repeat rule was needed much more than at 10 evals (139 re-asks in 20 jobs) and still let 16 exact repeats
  through after two re-asks (6 each in 29 px r4 and r8).
- 3/400 malformed proposals (pixelate with a "% of face width" line, read as blocks across the face: 20, 7 and 60).
  All at 29 px, none a job's best.

## Cost

opro_dedup $0.0285–0.0602/job, mean $0.040, **$0.805 for 20 jobs**. Tracked $7.653 + $2.78 untracked =
**$10.43 of $12.50; $2.07 left.**

## What this changes

- Claim A needs the budget attached to it. Written as "finds better settings in few evaluations" it stands; written
  as "beats Bayesian optimisation" it does not at 96 px.
- The next run (2026-12-15-b) tests two remedies for lock-in and late stagnation (a stall rule; handing over to TPE after 5
  proposals), a TPE without Haar, and re-scores the committed best settings on held-out images and identities.

`analysis.png`: top, mean best-so-far P×U by evaluation (band = min–max over 10 repeats); bottom, every evaluated point
per method; grey curves P×U = 0.25, 0.5, 0.7.
