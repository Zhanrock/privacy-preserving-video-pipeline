# Analysis of run 2026-12-16-a (written 2026-12-16)

Is the stall rule confirmed at both face sizes, and do the tuned settings survive an attacker who knows them? 20 evaluations,
10 repeats, random starts `start_point(2400 + r)`, Claude Haiku 4.5 at T = 0.7. Workflow run 49682082041, 120/120 jobs.
No tracebacks, no budget-cap stops.

## Searches

Best privacy x utility (start included), mean ± sd (ddof = 1; `summary.md` uses ddof = 0). p = one-sided Mann–Whitney U,
opro_explore greater.

| faces | method | after 5 | after 10 | after 20 | median | worst | p at 5 | p at 10 | p at 20 |
|---|---|---|---|---|---|---|---|---|---|
| 96 px | **opro_explore** | 0.644 | 0.656 ± 0.019 | **0.656 ± 0.019** | 0.653 | 0.638 | — | — | — |
| | tpe_nohaar | 0.507 | 0.582 ± 0.136 | 0.619 ± 0.125 | 0.662 | 0.267 | 0.22 | 0.081 | **0.71** |
| | tpe | 0.419 | 0.522 ± 0.198 | 0.589 ± 0.172 | 0.665 | 0.223 | 0.017 | 0.15 | **0.60** |
| | lhs | 0.377 | 0.505 ± 0.177 | 0.604 ± 0.073 | 0.629 | 0.454 | 0.001 | 0.023 | 0.11 |
| | random_matched | 0.380 | 0.496 ± 0.159 | 0.578 ± 0.106 | 0.635 | 0.364 | 0.005 | 0.002 | 0.005 |
| 29 px | **opro_explore** | 0.695 | 0.705 ± 0.026 | **0.710 ± 0.026** | 0.711 | 0.662 | — | — | — |
| | tpe_nohaar | 0.547 | 0.601 ± 0.129 | 0.662 ± 0.059 | 0.679 | 0.508 | 0.003 | 0.003 | 0.007 |
| | tpe | 0.462 | 0.518 ± 0.192 | 0.690 ± 0.014 | 0.687 | 0.677 | 0.003 | 0.003 | 0.038 |
| | lhs | 0.364 | 0.566 ± 0.136 | 0.631 ± 0.095 | 0.663 | 0.380 | 0.002 | 0.002 | 0.002 |
| | random_matched | 0.489 | 0.550 ± 0.136 | 0.583 ± 0.122 | 0.636 | 0.348 | 0.002 | 0.001 | 0.001 |

## Verdict

- **The stall rule is NOT confirmed under the rule written before the run.** That rule asked for p < 0.05 against
  random_matched and tpe at both face sizes. It beats random at both and TPE at 29 px, but not TPE at 96 px (p = 0.60).
- **TPE's typical 96 px search ends slightly higher** (median 0.665 vs 0.653, best 0.709 vs 0.703). The proposer's higher mean
  comes from having no failures: worst 0.638, against 0.223 for TPE and 0.267 for TPE without Haar.
- The second half of the rule (no search below 0.5) holds: 20/20 here, 30/30 with run 2026-12-15-b.
- **This run did not test the rescue.** Every 96 px search tried gaussian within two evaluations, so no lock-in occurred.
  The evidence that the rule rescues a locked-in search is still the two searches of 15-b.
- Pooled with 15-b (20 repeats, 96 px): 0.659 vs TPE 0.552 (p = 0.036; paired 0.006), vs TPE without Haar 0.625
  (p = 0.34; paired 0.35), vs random 0.537 (p = 0.0001). At 10 evaluations: vs TPE p = 0.012, vs TPE without Haar p = 0.002.
- Not better than the unmodified proposer of earlier runs (different starts): p = 0.58 at 96 px, 0.52 at 29 px.
- **The claim stays sample efficiency**: near its final value after 5 evaluations, gains 0.000 (96 px) and 0.005 (29 px) in
  evaluations 11–20, where TPE gains 0.067 and 0.173.

## Attackers that know the settings (free)

Same probes and gallery splits as the searches. `matched` = the attacker's gallery photo goes through the same resize and blur;
`oracle` = probe landmarks taken from the clear frame, which a real attacker does not have. The clear/redetect attacker
reproduces every search's privacy score exactly (220/220 searches).

Mean over the searches that ended at P x U > 0.6 (runs 14-b, 15-a, 15-b):

| faces | n | | clear gallery (used in searches) | matched gallery | clear, oracle | matched, oracle |
|---|---|---|---|---|---|---|
| 96 px | 87 | re-ID of a blurred face | 18.7 % | 22.5 % | 32.6 % | 34.7 % |
| | | P x U | 0.655 | 0.625 | 0.541 | 0.525 |
| 29 px | 47 | re-ID of a blurred face | 13.2 % | 15.6 % | 16.7 % | 19.1 % |
| | | P x U | 0.676 | 0.657 | 0.648 | 0.629 |

- **Knowing the settings does not break them.** Scoring each search with the better of the two realistic attackers lowers
  P x U by 0.023 (96 px) and 0.022 (29 px) on average, by 0.072 at most. The objective does not have to change for this attacker.
- **The order of methods barely moves.** Against TPE the proposer's p-values stay on the same side of 0.05 in every run.
- **But the tuned settings were never close to anonymous.** The best P x U still lets the attacker name about one blurred face in
  five at 96 px and one in eight at 29 px (chance 1 %). The paper has to say this next to every P x U number.
- **Settings that look like chance are not, for gaussian blur.** At 96 px, 101 px kernel 3.8 -> 8.8 %, 151 px 1.9 -> 6.0 %, 100 % of
  face 4.7 -> 9.5 %; at 29 px, 31 px kernel 3.2 -> 10.1 %, 45 px 1.6 -> 8.0 %. Pixelation with 16 px blocks or 3–4 blocks across
  the face and the solid mask stay within 3 % for realistic attackers. For light blur (gaussian 45 px at 96 px: 78.6 -> 67.2 %) the
  clear gallery is the better choice, so the adversary picks per setting.
- Landmarks matter more than the gallery at 96 px: pixelation with 12 px blocks 2.4 -> 24.2 % with clear-frame landmarks.
- Still a pre-trained recognizer. Not tested here: one trained on anonymized faces.

## Other checks

- **Fractional strengths.** The LLM may write 7.2 blocks or an even kernel; the baselines draw integers and odd kernels. 18–41 % of
  proposer evaluations use such values in the 20-evaluation runs. Dropping them changes its mean best by at most 0.002 and no
  p-value crosses 0.05 in any run, so the space is not what gives it the lead.
- Best settings: gaussian 69–73 px or 70 % of face width in 10/10 at 96 px; pixelation with 7–7.4 blocks across the face in 10/10
  at 29 px. The proposer never chose Haar (0/400); TPE did in 84, random in 118, the Latin hypercube in 134 of 400.
- 72 forced explorations in 400 evaluations; most went to settings known to score about 0 (8, 12, 16 px blocks; 51 px kernel at 29 px).
- 4 exact repeats got past the no-repeat rule, all at 29 px. One malformed proposal (pixelation with "% of face width").

## Cost

opro_explore $0.678 ($0.027–0.044/job). Tracked $9.070 + $2.78 untracked = **$11.85 of $12.50; $0.65 left.**

`analysis.png`: top, best-so-far P x U; bottom, all evaluated points. `attackers.png`: re-identification by attacker and setting.
