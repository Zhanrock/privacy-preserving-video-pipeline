# Analysis of run 2026-12-14-a (written 2026-12-14)

Random starts: every method of repeat r starts from the same seeded random configuration
(`search_space.start_point(2000 + r)`), instead of the shared Haar / gaussian-31 start used up to
run 2026-12-13-b. 10 evaluations after the start, 5 repeats, face scale 1.0 (median face 96 px) and
0.3 (29 px), 40 WiderFace images, aligned ArcFace attacker on 100 LFW ids, Claude Haiku 4.5 at
T = 0.7. Workflow run 49184206132, all 50 jobs finished, no errors or tracebacks in the run logs, no
budget-cap stops.

Starts (same for every method and both scales): r0 YuNet pixelate 2 blocks across the face; r1 YuNet
gaussian 24% of face width; r2 YuNet gaussian 131 px; r3 RetinaFace gaussian 145 px; r4 RetinaFace
gaussian 137 px. Their own P×U is 0.000–0.046, so no method is handed a good point.

## Headline

Best privacy × utility per repeat (start included); mean ± sd (ddof = 1); median; one-sided
Mann–Whitney U p for "opro_dedup > method" (p_O) and "textgrad_compact_dedup > method" (p_T), 5 vs 5.

| scale | method | best P×U per repeat (r0..r4) | mean ± sd | median | p_O | p_T |
|---|---|---|---|---|---|---|
| 1.0 | opro_dedup | 0.655 0.625 0.666 0.638 0.667 | 0.650 ± 0.018 | 0.655 | — | 0.35 |
| 1.0 | opro | 0.655 0.632 0.654 0.635 0.635 | 0.642 ± 0.011 | 0.635 | 0.83 | 0.34 |
| 1.0 | textgrad_compact_dedup | 0.676 0.329 0.703 0.235 0.324 | 0.454 ± 0.219 | 0.329 | 0.73 | — |
| 1.0 | tpe | 0.612 0.575 0.700 0.243 0.563 | 0.539 ± 0.174 | 0.575 | 0.075 | 0.66 |
| 1.0 | random_matched | 0.266 0.116 0.581 0.631 0.617 | 0.442 ± 0.236 | 0.581 | 0.008 | 0.35 |
| 0.3 | opro_dedup | 0.682 0.747 0.662 0.747 0.711 | 0.710 ± 0.038 | 0.711 | — | 0.97 |
| 0.3 | opro | 0.682 0.703 0.724 0.698 0.711 | 0.704 ± 0.015 | 0.703 | 0.42 | 0.95 |
| 0.3 | textgrad_compact_dedup | 0.602 0.671 0.591 0.724 0.523 | 0.622 ± 0.078 | 0.602 | 0.047 | — |
| 0.3 | tpe | 0.397 0.472 0.587 0.655 0.532 | 0.529 ± 0.100 | 0.532 | 0.006 | 0.075 |
| 0.3 | random_matched | 0.435 0.620 0.259 0.658 0.638 | 0.522 ± 0.172 | 0.620 | 0.006 | 0.27 |

Paired by start (same start, both scales, 10 pairs; one-sided Wilcoxon signed-rank, opro_dedup
greater): vs textgrad_compact_dedup 8/10 wins, p = 0.007; vs TPE 9/10, p = 0.002; vs random_matched
10/10, p = 0.001.

## Verdict

- **The plain LLM proposer (OPRO-style, sorted score history, no critique or gradient) is the method
  that works.** From random starts it reaches 0.63–0.67 at 96 px and 0.66–0.75 at 29 px in every one
  of its 20 jobs, with sd 0.01–0.04. It beats random_matched at both scales (p 0.008 / 0.006) and TPE
  at 29 px (p 0.006); at 96 px vs TPE p = 0.075, because TPE got lucky in r2 (0.700) and finished
  ≥ 0.56 in 4/5 repeats. Paired by start, it beats TPE in 9/10 cases.
- **The textual-gradient loop is not robust to the start.** At 96 px it reached 0.68 / 0.70 in two
  repeats and 0.24–0.33 in three; its mean (0.454) is no better than random_matched (0.442) or TPE
  (0.539). At 29 px it is worse than OPRO in every paired start (0.622 vs 0.710, p = 0.047). Run
  2026-12-13-b (shared Haar start) had it level with or ahead of OPRO; that advantage does not
  survive random starts. **The claim "the textual gradient is what makes the loop work" is not
  supported. The supported claim is "an LLM proposer with the score history beats random search and
  TPE at equal budget", and the gradient step is an ablation that hurts.**
- **Why TextGrad fails at 96 px (r1, r3, r4).** All three never tried the region every OPRO repeat
  converged to (gaussian, kernel 65–71 px, or 65–75% of face width, P ≈ 0.8, U ≈ 0.85). Instead it
  oscillated across the detectability cliff: r1 YuNet pixelate 8–11 blocks across the face (P×U ≤
  0.33); r3 RetinaFace pixelate, switching between "N blocks across the face" and "N px blocks" whose
  strengths run in opposite directions (6 relative = strong, 6 absolute = weak), scoring 0 or ≈ 0.05
  on 8/10 evals; r4 RetinaFace alternating pixelate 2–6 blocks (U = 0) with gaussian 25–35 px
  (P ≈ 0). r3 and r4 kept the start's RetinaFace in 10/10 evals; OPRO from the same starts moved to
  YuNet. The critique-then-edit step makes local edits to the current text, so a bad start region
  is hard to leave, and the two pixelate scales invite sign errors. OPRO writes a fresh proposal
  from the whole sorted history and goes to the known-good gaussian band within 2–4 evals.
- **OPRO's 96 px answer is consistent:** best configs are YuNet (one RetinaFace) gaussian absolute
  65–71 px, conf 0.45–0.65. At 29 px: YuNet pixelate 7–7.2 blocks across the face (8/10 jobs) or
  gaussian 23 px. These match the 96 px / 29 px optima TextGrad found in earlier runs, so the
  optimum is stable across methods; what differs is how reliably each method reaches it.
- **Dedup:** fired 2× (OPRO 96 px) and 9× (OPRO 29 px), 5× TextGrad 29 px; 0 at 96 px TextGrad.
  opro vs opro_dedup not distinguishable (p 0.17 / 0.42). opro and opro_dedup r0 at 96 px made the
  identical 10 proposals (same start, near-deterministic model), so these two columns are not
  independent of each other; each column's repeats are, since starts differ.
- **Speed:** OPRO's mean best after 4 evals is 0.59 (96 px) and 0.67 (29 px); TPE and random need
  all 10 evals to reach 0.44–0.54 (figure, bottom row).
- **Repeats / parser:** 0–2 exact repeated configs per job (OPRO without dedup), none in baselines. No
  parser misreads found: every LLM config's strength line parsed to the value written.

## Cost

textgrad_compact_dedup $0.120–0.159/job ($1.334 for 10); opro $0.011/job ($0.109); opro_dedup
$0.011–0.015/job ($0.124). Run total $1.567. Tracked spend over all run branches
$6.618 + $2.78 untracked = **$9.40 of $12.50; $3.10 left.**

## What this changes

- The paper's method claim moves from "textual gradients" to "an LLM-in-the-loop proposer with score
  history (agentic search loop)", with TextGrad-style critique as an ablation that is less robust.
  This still fits the agentic-loop framing; it is a weaker novelty claim on the method side.
- USENIX (26 Jan) condition "A holds against more repeats, BO, grid and a no-gradient ablation":
  A holds for the LLM proposer vs random and TPE; the no-gradient ablation went against the
  gradient. Next run (2026-12-14-b) confirms opro_dedup with 10 repeats per scale and adds a Latin
  hypercube (grid-like) baseline.

`analysis.png`: top, every evaluated point (privacy vs utility) per method; bottom, mean best-so-far
P×U by evaluation.
