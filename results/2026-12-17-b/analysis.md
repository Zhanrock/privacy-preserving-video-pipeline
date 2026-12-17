# Runs 2026-12-17-a and 2026-12-17-b: all LFW people, a second recognizer, trained-attacker searches, full recall

Recomputed by `python scripts/analyze_scaled.py results`; its full output is `analysis_output.txt`. P×U uses each recognizer's own clear-face
rate and the larger gallery's chance level (1/1,680, or 1/840 for the trained attacker and its control). One-sided Mann–Whitney, proposer greater.

## Primary test: fails
Best-of-20 configurations of run 2026-12-16-a, ArcFace with clear gallery, 1,680 people. Pre-set rule: a lead found on 100 people stays in the paper only if it holds here.

| faces | method | P×U, 100 people | P×U, 1,680 people | worst | p |
|---|---|---|---|---|---|
| 96 px | opro_explore | 0.656 | 0.740 ± 0.014 | 0.717 | |
| 96 px | tpe | 0.589 | 0.661 ± 0.174 | 0.267 | 0.37 |
| 96 px | random_matched | 0.578 | 0.640 ± 0.142 | 0.392 | 0.15 |
| 29 px | opro_explore | 0.710 | 0.718 ± 0.024 | 0.685 | |
| 29 px | tpe | 0.690 | 0.757 ± 0.024 | 0.717 | 0.998 (two-sided 0.006, **TPE ahead**) |
| 29 px | random_matched | 0.583 | 0.676 ± 0.134 | 0.394 | 0.71 |

- **No 20-evaluation lead holds**, neither over TPE at 29 px nor over random search at either size. All three were expected to.
- Why: with 1,680 candidates the clear-gallery attacker is weak (3 to 11 % on tuned settings), so P saturates and P×U follows utility. At 29 px TPE's settings keep
  86 % of the faces detectable, the proposer's 81 %. The settings were tuned on 100 people, so this tests transfer to a larger gallery, not search on it.
- The rank correlation of P×U between 100 and 1,680 people is 0.70 at 96 px and 0.31 at 29 px. **A gallery of 100 people is too small an objective.**
- What survives: the proposer's worst search (0.717 and 0.685 against 0.267 and 0.717 for TPE, 0.392 and 0.394 for random). At 29 px TPE had no bad search either.

## Secondary
- ArcFace, trained attacker: the proposer beats random at both sizes (p 0.032, 0.0014); TPE at neither (p 0.52, 0.11; on 100 people the 29 px lead had p 0.001).
- SFace: no lead over any method at either size.
- Tuned settings (searches above 0.6), re-ID with 95 % bootstrap interval over people:
  - 96 px: ArcFace clear 6.1 [5.4, 6.7], matched 11.5 [10.5, 12.7], trained 22.4 [20.9, 24.0] %; SFace 0.6, 5.1, 8.7 [7.9, 9.7] %.
  - 29 px: ArcFace clear 5.1 [4.6, 5.5], matched 6.9 [6.3, 7.6], trained 15.3 [14.3, 16.2] %; SFace 0.6, 2.8, 5.1 [4.6, 5.7] %.
  - Chance is 0.06 % (trained: 0.12 %). The control for the trained attacker, clear gallery of the same 840 people: 8.2 and 6.7 %.
- 29 px, trained ArcFace: tuned gaussian 21.9 %, tuned pixelation 9.0 %. The family difference seen on 100 people holds, also with SFace (9.1 and 1.3 %).
- FaceNet did not load (its weight file is in a format `torch.load` now refuses), so its tests are **not run** here. Rerun as `scaled_facenet`.
- Recall: full WIDER FACE val has 1,858 usable images with 3,263 faces. At the proposer's thresholds the 30-image sample differs by at most 0.029, below the pre-set 0.05.
  Largest difference at any threshold used: YuNet 0.099, at 0.88. With full recall the primary result is the same; one secondary test changes sides (random at 96 px, trained, p 0.032 -> 0.093).

## Free searches against the trained attacker (2026-12-17-a, 100 people, 20 evaluations, 10 repeats)
| faces | random | TPE | TPE without Haar |
|---|---|---|---|
| 96 px | 0.397 ± 0.116 | 0.459 ± 0.107 | 0.461 ± 0.110 |
| 29 px | 0.509 ± 0.092 | 0.505 ± 0.125 | 0.518 ± 0.044 |

No difference is significant. Their best settings still leave 32 to 38 % (96 px) and 18 to 23 % (29 px) identifiable. Tuning against the stronger attacker with 20 evaluations does
not buy a lower residual rate at 96 px than the settings tuned against the plain attacker have (32 to 37 %, run 2026-12-16-b).

ChokePoint probe: P1E has 300 tracks (25 people, 3 cameras, 4 sessions) of grey 96x96 crops, faces about 70 px wide, YuNet finds 516 of 518. Usable.
