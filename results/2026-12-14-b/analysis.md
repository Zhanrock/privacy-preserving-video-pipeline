# Analysis of run 2026-12-14-b (written 2026-12-15)

Confirmation run for the LLM proposer from random starts. 10 evaluations after the start, **10 repeats
per face scale**, face scale 1.0 (median face 96 px) and 0.3 (29 px), 40 WiderFace images, aligned
ArcFace attacker on 100 LFW ids, Claude Haiku 4.5 at T = 0.7. Repeat r of every method starts from
`search_space.start_point(2100 + r)`; baselines use seeds rep + 100 (new samples vs 14-a). Methods:
opro_dedup (unchanged from 14-a), random_matched, tpe (unchanged), **lhs** (new seeded Latin hypercube
over the same five knobs). Workflow run 49284193300, 80/80 jobs, started 12:16Z, finished 12:44Z. No
tracebacks or errors in the run logs (only OpenCV DNN backend warnings), no budget-cap stops.

## Headline

Best privacy × utility per repeat (start included); mean ± sd (ddof = 1); median; one-sided
Mann–Whitney U p for "opro_dedup > method", 10 vs 10.

| scale | method | best P×U per repeat (r0..r9) | mean ± sd | median | p |
|---|---|---|---|---|---|
| 1.0 | opro_dedup | 0.656 0.656 0.669 0.679 0.280 0.652 0.668 0.670 0.668 0.627 | 0.622 ± 0.121 | 0.662 | — |
| 1.0 | tpe | 0.604 0.513 0.672 0.323 0.511 0.291 0.681 0.425 0.422 0.609 | 0.505 ± 0.138 | 0.512 | 0.044 |
| 1.0 | random_matched | 0.469 0.294 0.119 0.682 0.452 0.159 0.242 0.618 0.575 0.547 | 0.416 ± 0.199 | 0.461 | 0.006 |
| 1.0 | lhs | 0.165 0.258 0.362 0.323 0.483 0.635 0.598 0.425 0.227 0.323 | 0.380 ± 0.155 | 0.343 | 0.0008 |
| 0.3 | opro_dedup | 0.658 0.724 0.610 0.696 0.724 0.724 0.695 0.695 0.708 0.742 | 0.698 ± 0.038 | 0.702 | — |
| 0.3 | tpe | 0.485 0.607 0.508 0.496 0.565 0.512 0.643 0.604 0.533 0.548 | 0.550 ± 0.053 | 0.541 | 0.0001 |
| 0.3 | random_matched | 0.062 0.472 0.076 0.697 0.455 0.623 0.529 0.652 0.596 0.568 | 0.473 ± 0.226 | 0.549 | 0.0007 |
| 0.3 | lhs | 0.550 0.308 0.379 0.252 0.484 0.650 0.608 0.147 0.696 0.459 | 0.453 ± 0.180 | 0.472 | 0.0004 |

(`summary.md` prints sd with ddof = 0, hence its slightly smaller sd values.)

Paired by start (one-sided Wilcoxon signed-rank, opro_dedup greater):

| vs | 96 px wins, p | 29 px wins, p | both scales (20 pairs) |
|---|---|---|---|
| TPE | 7/10, 0.032 | 10/10, 0.001 | 17/20, p = 0.0003 |
| random_matched | 8/10, 0.014 | 9/10, 0.002 | 17/20, p = 0.0001 |
| lhs | 9/10, 0.005 | 10/10, 0.001 | 19/20, p < 0.0001 |

Pooled with run 14-a (same protocol, different starts and seeds; 15 repeats per scale): opro_dedup
0.632 ± 0.098 vs TPE 0.516 ± 0.145 (p 0.009) and random_matched 0.425 ± 0.204 (p 0.0002) at 96 px;
0.702 ± 0.037 vs TPE 0.543 ± 0.069 (p < 0.0001) and random_matched 0.489 ± 0.204 (p < 0.0001) at 29 px.

## Verdict

- **Confirmed: the LLM proposer beats random search, TPE and a Latin hypercube at both face sizes
  with 10 independent starts per size.** The 96 px TPE comparison that was p = 0.075 at n = 5 is now
  p = 0.044 unpaired, 0.032 paired, 0.009 pooled over 15 repeats. At 29 px every comparison is
  p ≤ 0.001 and the proposer beats TPE and LHS from all 10 starts.
- **Latin hypercube is the weakest baseline** (0.380 / 0.453), below random_matched; with 10 points in a
  5-D space, space-filling spends most points on the large P×U ≈ 0 region. It closes the "grid search"
  gap of the January condition but is not a stronger competitor.
- **One proposer failure at 96 px (r4, 0.280).** Start: Haar, gaussian 144 % of face width (P×U 0.011).
  Eval 1 switched to pixelation in "N blocks across the face" and the proposer stayed there for all
  10 evals, walking 8 → 6 → 5 → 7 → 10 → 9 → 11 → 12 blocks: 5–8 blocks give U ≈ 0, 10–12 give
  P×U 0.15–0.28 (P drops as U rises). It never tried gaussian, which every other 96 px repeat
  converged to by eval 2–5. In the 2026-11-05 audit at 96 px, 8 blocks across the face leaves 2 % of faces
  detectable and 12 blocks leaves 68 % re-identifiable, so this family has only a narrow band between
  the cliffs; this is a family lock-in, not a parser error. In 14-a's 10 jobs at 96 px this did not happen; the
  proposer's failure rate is now 1/30 jobs over 14-a + 14-b. TextGrad's failure mode in 14-a was the
  same kind (pixelation cliff), in 3/5 jobs.
- **Convergence is the same as in 14-a:** 96 px best configs are gaussian 65–73 px kernels (9/10; YuNet
  in 8, RetinaFace in 1), conf 0.41–0.52. 29 px: pixelation 7–7.2 blocks across the face (8/10) or
  gaussian 19–23 px (2/10). Best single point of the run: 0.742 (29 px r9, YuNet, conf 0.47, pad 4,
  7 blocks across the face).
- **Speed:** the proposer reaches P×U ≥ 0.6 in 19/20 jobs (median at eval 2); random_matched in 5/20
  (median eval 8), TPE 7/20 (median eval 5), LHS 4/20 (median eval 6.5). Mean best after 5 evals:
  0.59 / 0.64 (proposer) vs 0.44 / 0.39 (TPE), 0.31 / 0.35 (random), 0.30 / 0.35 (LHS).
- **Domain prior again:** the proposer chose Haar 0/200 times; random_matched 78/200, LHS 66/200,
  TPE 58/200 (Haar's recall caps privacy < 0.5).
- **Repeats / parser:** no exact repeated config in any proposer job; the no-repeat rule fired in 7
  jobs (once each). Two malformed LLM proposals out of 200 (1 %): "pixelate" with a gaussian strength
  line ("Gaussian kernel size = 51", 29 px r3 eval) fell back to 25 px blocks (P 0.93, U 0); "pixelate"
  with "Kernel 8 % of face width" (96 px r4 eval 3) was read as 8 blocks across the face. Both are
  inconsistent proposals rather than misreads of a consistent one; neither was the job's best, and
  every other proposal's strength line parsed to the value written.

## Cost

opro_dedup $0.0107–0.0139/job, **$0.229 for 20 jobs** (mean $0.0114). Baselines free.
Tracked spend over all run branches $6.847 + $2.78 untracked = **$9.63 of $12.50; $2.87 left.**

## What this changes

- The January condition "A holds against more repeats, grid search, Bayesian optimisation and a
  no-gradient ablation" is now met for the LLM proposer (claim A in its revised form: an LLM
  proposer with score history beats search at equal budget). The textual-gradient step stays an
  ablation that hurts robustness (run 14-a).
- Open questions a reviewer will ask next: does TPE/random catch up with a larger budget (20–40
  evals), and do the tuned settings hold on held-out images and identities. The next run
  (2026-12-15-a) tests the 20-evaluation budget.

`analysis.png`: top, mean best-so-far P×U by evaluation (band = min–max over 10 repeats); bottom,
every evaluated point per method; grey curves P×U = 0.25, 0.5, 0.7.
