# Run 2026-12-16-b: attacker trained on anonymized faces; free baselines at 100 evaluations

80 of 80 jobs finished, all trained-attacker parts complete (66 settings at 96 px, 58 at 29 px). No API cost.

## The trained attacker meets the pre-set rule for changing the objective
Rule set before the run: if the trained attacker lowers the mean P×U of run 2026-12-16-a's proposer configurations by more
than 0.10 at either size, the search objective has to use it and every search has to be rerun.

| faces | method (16-a, 20 evals) | P×U plain | P×U trained | drop | re-ID plain | matched gallery | trained |
|---|---|---|---|---|---|---|---|
| 96 px | opro_explore | 0.656 | 0.519 | **0.137** | 19.5 % | 22.1 % | 36.2 % |
| 96 px | tpe_nohaar | 0.619 | 0.497 | 0.123 | 21.7 % | 22.3 % | 37.0 % |
| 96 px | lhs | 0.604 | 0.481 | 0.123 | 16.7 % | 20.3 % | 33.0 % |
| 96 px | tpe | 0.589 | 0.473 | 0.116 | 22.7 % | 20.9 % | 37.0 % |
| 96 px | random_matched | 0.578 | 0.461 | 0.118 | 15.7 % | 19.7 % | 32.2 % |
| 29 px | opro_explore | 0.710 | 0.665 | 0.045 | 8.7 % | 5.9 % | 14.5 % |
| 29 px | tpe | 0.690 | 0.583 | 0.107 | 15.5 % | 15.7 % | 28.4 % |
| 29 px | tpe_nohaar | 0.662 | 0.554 | 0.108 | 15.9 % | 16.4 % | 29.1 % |
| 29 px | lhs | 0.631 | 0.531 | 0.101 | 14.8 % | 15.7 % | 28.0 % |
| 29 px | random_matched | 0.583 | 0.474 | 0.109 | 22.3 % | 21.2 % | 36.5 % |

- Searches that ended above P×U 0.6: re-ID 18.0 -> 35.3 % at 96 px (40 searches) and 15.0 -> 26.5 % at 29 px (43), chance 1 %.
- The second half of the rule is not met: the proposer still beats random_matched under the trained attacker (p 0.004 and 0.0001).
- Order of methods under the trained attacker: at 96 px still no lead over TPE (p 0.48) or tpe_nohaar (p 0.60), now a lead over lhs
  (p 0.011); at 29 px the lead over TPE grows (p 0.001, was 0.038), because the proposer's pixelation settings lose less.
- Audit settings: strong gaussian blur is far from chance (96 px: 101 px kernel 3.8 -> 16.4 %, 151 px 1.9 -> 12.4 %, 100 % of face width
  4.7 -> 17.4 %). Large-block pixelation reaches 5 to 7 %. Only the solid mask stays at chance (1.6 %, 1.0 %).
- Not to be confused with run 2026-12-16-a's **matched-gallery** attacker, which is the one that gives 18.7 -> 22.5 % and costs 0.02.

## Free baselines at 100 evaluations (sd with n - 1)
| faces | method | 20 evals | 50 evals | 100 evals | worst at 100 | evals until its mean reaches the proposer's after 5 / 20 |
|---|---|---|---|---|---|---|
| 96 px | tpe | 0.582 ± 0.172 | 0.642 ± 0.152 | 0.687 ± 0.081 | 0.457 | 54 / 68 |
| 96 px | tpe_nohaar | 0.653 ± 0.033 | 0.676 ± 0.020 | 0.693 ± 0.018 | 0.665 | 19 / 21 |
| 96 px | random_matched | 0.487 ± 0.185 | 0.563 ± 0.122 | 0.654 ± 0.057 | 0.576 | 82 / not reached |
| 29 px | tpe | 0.616 ± 0.094 | 0.697 ± 0.053 | 0.726 ± 0.037 | 0.679 | 48 / 74 |
| 29 px | tpe_nohaar | 0.627 ± 0.053 | 0.691 ± 0.026 | 0.709 ± 0.027 | 0.684 | 53 / not reached |
| 29 px | random_matched | 0.574 ± 0.135 | 0.635 ± 0.073 | 0.672 ± 0.034 | 0.611 | not reached |

Proposer with the stall rule (run 2026-12-16-a, other starts, so a comparison across runs): 0.644 / 0.656 at 96 px and 0.695 / 0.710 at
29 px after 5 / 20 evaluations. With 100 free evaluations TPE ends higher at 96 px (two-sided reading: p 0.002 in TPE's favour) and
level at 29 px (p 0.26). Best point seen by any baseline: 0.717 and 0.761. The proposer buys evaluations, not a better optimum.
