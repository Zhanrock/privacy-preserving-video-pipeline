# Analysis of run 2026-12-15-b (written 2026-12-16)

Can the LLM proposer escape lock-in, how much of its lead is just knowing that Haar is bad, and do the tuned settings
hold on unseen data? 96 px faces only (scale 1.0), 20 evaluations, 10 repeats from random starts `start_point(2300 + r)`,
Claude Haiku 4.5 at T = 0.7. Workflow run 49538556051, 70/70 jobs. No tracebacks, no budget-cap stops.

## Searches

Best privacy x utility (start included), mean ± sd (ddof = 1; `summary.md` uses ddof = 0). p = one-sided Mann–Whitney U.

| method | after 5 | after 10 | after 20 | median | worst | p: below opro_explore | p: below opro_dedup |
|---|---|---|---|---|---|---|---|
| **opro_explore** (stall rule) | 0.564 | 0.585 ± 0.164 | **0.662 ± 0.017** | 0.660 | **0.639** | — | 0.63 |
| opro_dedup (control) | 0.585 | 0.624 ± 0.124 | 0.624 ± 0.123 | 0.660 | 0.278 | 0.40 | — |
| opro_tpe (5 LLM, then TPE) | 0.566 | 0.566 ± 0.185 | 0.620 ± 0.138 | 0.657 | 0.229 | 0.41 | 0.52 |
| tpe_nohaar | 0.270 | 0.494 ± 0.169 | 0.631 ± 0.055 | 0.646 | 0.515 | 0.15 | 0.29 |
| tpe | 0.382 | 0.458 ± 0.210 | 0.516 ± 0.172 | 0.600 | 0.148 | 0.002 | 0.009 |
| random_matched | 0.289 | 0.410 ± 0.207 | 0.496 ± 0.199 | 0.579 | 0.107 | 0.006 | 0.023 |

Paired by start at 20 evaluations (one-sided Wilcoxon), opro_explore vs TPE p = 0.002 (9/10), random 0.010 (8/10),
tpe_nohaar 0.25 (5/10), opro_dedup 0.31 (3/10).

## Verdict

- **opro_explore meets the decision rule written before the run** (mean above opro_dedup and TPE, no repeat below 0.5).
  It is the only method whose worst search is above 0.6. opro_tpe does not qualify (one repeat at 0.229).
- **What the rule changes is the worst case, not the typical case.** Medians are equal (0.660). It is not significantly
  better than opro_dedup (p = 0.40): lock-in is rare, so 10 repeats cannot show that.
- **Both locked-in searches were rescued.** r2 went 0.27 -> 0.52 at the forced switch at evaluation 14 (gaussian 60 % of
  face width), then 0.655 at 17. r3 went 0.28 -> 0.54 at 11, then 0.664. The control stayed at 0.278 in r2. In r3 the control
  happened to try gaussian at evaluation 2, so r3 is not a like-for-like rescue.
- **The rule costs nothing visible but is clumsy.** 35 forced explorations in 200 evaluations; once gaussian is found
  many go to pixelation settings already known to score about 0 (8 or 12 px blocks).
- **Knowing that Haar is bad explains most of the late gap, not the early one.** At 20 evaluations TPE without Haar
  (0.631) is not distinguishable from either proposer (p = 0.15 and 0.29). At 10 evaluations it is still behind opro_dedup
  (0.494 vs 0.624, p = 0.001) and opro_explore (p = 0.009); at 5, 0.270 vs 0.585. So the sample-efficiency claim survives
  a baseline given the same detector knowledge; "better at 20 evaluations" does not.
- **The control and TPE pair moved relative to 15-a**, where TPE was ahead (0.610 vs 0.584). Pooling both runs (20 repeats,
  96 px, 20 evaluations): opro_dedup 0.604 ± 0.140, TPE 0.563 ± 0.139, p = 0.013 unpaired but 0.072 paired by start. Treat
  96 px at 20 evaluations as a small, unsettled edge.
- At 10 evaluations and 96 px, pooled over 14-a, 14-b, 15-a and 15-b (35 repeats): opro_dedup 0.616 ± 0.124, TPE
  0.484 ± 0.169 (p = 0.0002), random 0.400 ± 0.204 (p < 0.0001). Lock-in: 4 of 35 searches.

## Held-out check (free)

The best configuration of each of the 160 searches of 14-b and 15-a, re-scored on 168 usable WIDER FACE images outside the tuning
sample (241 drawn) and 100 other LFW identities. Selection used the tuning score only.

| run | faces | opro_dedup tuning -> held-out | TPE | random | LHS | p vs TPE, held-out (tuning) |
|---|---|---|---|---|---|---|
| 14-b (10 evals) | 96 px | 0.622 -> 0.604 | 0.505 -> 0.507 | 0.416 -> 0.417 | 0.380 -> 0.384 | **0.081** (0.044) |
| 14-b (10 evals) | 29 px | 0.698 -> 0.675 | 0.550 -> 0.550 | 0.473 -> 0.473 | 0.453 -> 0.457 | 0.0003 (0.0001) |
| 15-a (20 evals) | 96 px | 0.584 -> 0.573 | 0.610 -> 0.599 | 0.514 -> 0.514 | 0.551 -> 0.537 | 0.40 (0.26) |
| 15-a (20 evals) | 29 px | 0.709 -> 0.684 | 0.607 -> 0.601 | 0.599 -> 0.595 | 0.595 -> 0.592 | 0.003 (0.0007) |

- **The settings transfer.** Mean change -0.007 (sd 0.022, worst -0.065); Spearman between tuning and held-out 0.97.
- The proposer loses slightly more than the baselines (-0.012 to -0.025 against -0.015 to +0.004), as expected when a method
  refines further on the tuning data. The order of methods does not change in any of the four blocks.
- **The 96 px, 10-evaluation lead over TPE in 14-b is no longer significant on held-out data** (p = 0.081, n = 10). The 29 px
  leads hold. The pooled 35-repeat result has not been re-scored on held-out data.
- Reference: pixelation with 25 px blocks gives P x U = 0 (nothing detectable) at both sizes; gaussian 45 px gives 0.206 at 96 px
  (privacy 0.21) and 0.007 at 29 px (utility 0.01).

## Other checks

- Best settings: gaussian with a 65–73 px kernel or 70–73 % of face width in 28 of the 30 LLM-started searches. The two others are
  the locked-in pixelation searches of opro_dedup r2 and opro_tpe r3.
- TPE after five LLM points mostly explores: 21/150 of its evaluations are solid masks (utility 0), 29/150 use Haar.
- One proposal in opro_explore and one in opro_tpe gave pixelation a "% of face width" strength (read as 40 blocks, P x U 0).
  Neither was a job's best. Exact repeats that got past the no-repeat rule: 3 (opro_dedup), 2 (opro_explore).

## Cost

opro_dedup $0.360 ($0.029–0.048/job), opro_explore $0.333 ($0.028–0.042/job), opro_tpe $0.047 ($0.005/job): **$0.740**.
Tracked $8.392 + $2.78 untracked = **$11.17 of $12.50; $1.33 left.**

`analysis.png`: left, best-so-far P x U; right, tuning against held-out score.
