# Analysis of run 2026-12-17-c (pre-registered, see experiments/LOG.md)

Produced by `python scripts/analyze_17c.py results`. P is recomputed with the gallery's chance level, as in analyze_scaled.py.

```
## 1. scaled_short: 10 and 20 evaluations on all LFW people

### 96 px: 1680 people, 77 settings, 105 searches
@10 arcface  raw_clear  opro_dedup 0.690 (n 25, worst 0.334) | tpe 0.571 (n 25, worst 0.259) p 0.0001 | random_matched 0.479 (n 25, worst 0.089) p 0.0012 PRIMARY
@10 arcface  trained    opro_dedup 0.577 (n 25, worst 0.336) | tpe 0.461 (n 25, worst 0.256) p 0.0000 | random_matched 0.380 (n 25, worst 0.084) p 0.0000
@10 facenet  raw_clear  opro_dedup 0.749 (n 25, worst 0.418) | tpe 0.648 (n 25, worst 0.300) p 0.1708 | random_matched 0.603 (n 25, worst 0.089) p 0.0841
@10 facenet  trained    opro_dedup 0.729 (n 25, worst 0.412) | tpe 0.628 (n 25, worst 0.296) p 0.1386 | random_matched 0.578 (n 25, worst 0.088) p 0.0536
@10 sface    raw_clear  opro_dedup 0.748 (n 25, worst 0.425) | tpe 0.643 (n 25, worst 0.300) p 0.1302 | random_matched 0.594 (n 25, worst 0.089) p 0.0228
@10 sface    trained    opro_dedup 0.688 (n 25, worst 0.419) | tpe 0.577 (n 25, worst 0.287) p 0.0039 | random_matched 0.518 (n 25, worst 0.086) p 0.0047
@20 arcface  raw_clear  opro_dedup 0.662 (n 10, worst 0.334) | tpe 0.657 (n 10, worst 0.496) p 0.0270 | random_matched 0.617 (n 10, worst 0.267) p 0.1207
@20 arcface  trained    opro_dedup 0.558 (n 10, worst 0.336) | tpe 0.557 (n 10, worst 0.421) p 0.0270 | random_matched 0.489 (n 10, worst 0.213) p 0.0320
@20 facenet  raw_clear  opro_dedup 0.723 (n 10, worst 0.418) | tpe 0.687 (n 10, worst 0.519) p 0.0810 | random_matched 0.760 (n 10, worst 0.387) p 0.7637
@20 facenet  trained    opro_dedup 0.705 (n 10, worst 0.412) | tpe 0.669 (n 10, worst 0.507) p 0.0810 | random_matched 0.730 (n 10, worst 0.376) p 0.7863
@20 sface    raw_clear  opro_dedup 0.724 (n 10, worst 0.425) | tpe 0.685 (n 10, worst 0.519) p 0.0521 | random_matched 0.739 (n 10, worst 0.387) p 0.5749
@20 sface    trained    opro_dedup 0.667 (n 10, worst 0.419) | tpe 0.636 (n 10, worst 0.478) p 0.0320 | random_matched 0.642 (n 10, worst 0.361) p 0.4549

### 29 px: 1680 people, 72 settings, 105 searches
@10 arcface  raw_clear  opro_dedup 0.724 (n 25, worst 0.639) | tpe 0.602 (n 25, worst 0.033) p 0.0005 | random_matched 0.566 (n 25, worst 0.130) p 0.0348 PRIMARY
@10 arcface  trained    opro_dedup 0.678 (n 25, worst 0.573) | tpe 0.521 (n 25, worst 0.038) p 0.0000 | random_matched 0.483 (n 25, worst 0.114) p 0.0000
@10 facenet  raw_clear  opro_dedup 0.744 (n 25, worst 0.654) | tpe 0.675 (n 25, worst 0.424) p 0.0525 | random_matched 0.636 (n 25, worst 0.238) p 0.2047
@10 facenet  trained    opro_dedup 0.735 (n 25, worst 0.646) | tpe 0.656 (n 25, worst 0.416) p 0.0348 | random_matched 0.616 (n 25, worst 0.234) p 0.0663
@10 sface    raw_clear  opro_dedup 0.745 (n 25, worst 0.657) | tpe 0.663 (n 25, worst 0.306) p 0.0525 | random_matched 0.620 (n 25, worst 0.238) p 0.0797
@10 sface    trained    opro_dedup 0.730 (n 25, worst 0.651) | tpe 0.614 (n 25, worst 0.193) p 0.0003 | random_matched 0.564 (n 25, worst 0.227) p 0.0002
@20 arcface  raw_clear  opro_dedup 0.728 (n 10, worst 0.675) | tpe 0.661 (n 10, worst 0.492) p 0.0866 | random_matched 0.698 (n 10, worst 0.450) p 0.6474
@20 arcface  trained    opro_dedup 0.681 (n 10, worst 0.615) | tpe 0.575 (n 10, worst 0.452) p 0.0010 | random_matched 0.569 (n 10, worst 0.320) p 0.0012
@20 facenet  raw_clear  opro_dedup 0.748 (n 10, worst 0.708) | tpe 0.689 (n 10, worst 0.496) p 0.3811 | random_matched 0.787 (n 10, worst 0.544) p 0.9754
@20 facenet  trained    opro_dedup 0.739 (n 10, worst 0.697) | tpe 0.676 (n 10, worst 0.490) p 0.1627 | random_matched 0.765 (n 10, worst 0.537) p 0.9591
@20 sface    raw_clear  opro_dedup 0.749 (n 10, worst 0.707) | tpe 0.688 (n 10, worst 0.496) p 0.2725 | random_matched 0.778 (n 10, worst 0.545) p 0.9707
@20 sface    trained    opro_dedup 0.734 (n 10, worst 0.692) | tpe 0.647 (n 10, worst 0.479) p 0.0026 | random_matched 0.694 (n 10, worst 0.540) p 0.0866

## 2. scaled_facenet: best-of-20 of 2026-12-16-a, FaceNet

### 96 px: 1680 people, 66 settings, 50 searches
@20 facenet  raw_clear  opro_explore 0.789 (n 10, worst 0.761) | tpe 0.724 (n 10, worst 0.367) p 0.1537 | tpe_nohaar 0.760 (n 10, worst 0.633) p 0.2603 | lhs 0.718 (n 10, worst 0.461) p 0.1923 | random_matched 0.677 (n 10, worst 0.407) p 0.1923
@20 facenet  trained    opro_explore 0.769 (n 10, worst 0.741) | tpe 0.704 (n 10, worst 0.359) p 0.1365 | tpe_nohaar 0.739 (n 10, worst 0.609) p 0.2137 | lhs 0.698 (n 10, worst 0.451) p 0.1923 | random_matched 0.659 (n 10, worst 0.396) p 0.1365

### 29 px: 1680 people, 58 settings, 50 searches
@20 facenet  raw_clear  opro_explore 0.736 (n 10, worst 0.704) | tpe 0.794 (n 10, worst 0.734) p 0.9986 | tpe_nohaar 0.768 (n 10, worst 0.523) p 0.9872 | lhs 0.729 (n 10, worst 0.388) p 0.9072 | random_matched 0.741 (n 10, worst 0.410) p 0.9775
@20 facenet  trained    opro_explore 0.730 (n 10, worst 0.695) | tpe 0.780 (n 10, worst 0.727) p 0.9986 | tpe_nohaar 0.752 (n 10, worst 0.516) p 0.9813 | lhs 0.714 (n 10, worst 0.384) p 0.8637 | random_matched 0.724 (n 10, worst 0.398) p 0.9681

## 3. ChokePoint (25 people, surveillance video, 1,680 LFW distractors)

### 96 px: 872 probes, 28 lost, face 66.0 px, 65 shared settings
PRIMARY rank correlation of trained re-ID, LFW vs ChokePoint: 0.589 -> carry-over FAILS (rule >= 0.8)
detection rate: LFW mean 0.689, ChokePoint mean 0.037, rank correlation 0.404
tuned (47 settings) arcface : frame clear 0.7 trained 2.6, track trained 3.7
tuned (47 settings) facenet : frame clear 0.0 trained 0.3, track trained 0.5
tuned (47 settings) sface   : frame clear 0.0 trained 1.6, track trained 2.2
tuned settings detection rate: ChokePoint 0.017, LFW 0.810
audit rows (detected %, ArcFace frame trained %, LFW detected %):
  gaussian_a101_p15        0.0   0.1  17.2
  gaussian_a151_p15        0.0   0.1   1.3
  gaussian_a31_p15        35.4  43.1  99.6
  gaussian_a45_p15         5.0   6.8  99.1
  gaussian_a75_p15         0.0   0.1  79.4
  gaussian_r100_p15        0.0   0.3  26.6
  gaussian_r30_p15        69.6  79.7  99.6
  gaussian_r50_p15        26.9  31.6  98.9
  pixelate_a12_p15         0.0   0.1   0.3
  pixelate_a16_p15         0.0   0.2   0.0
  pixelate_a25_p15         0.0   0.1   0.0
  pixelate_a8_p15          0.0   1.7  76.0
  pixelate_r12_p15        20.1  25.9  72.6
  pixelate_r3_p15          0.0   0.1   0.0
  pixelate_r4_p15          0.0   0.2   0.0
  pixelate_r6_p15          0.0   0.5   0.0
  pixelate_r8_p15          0.0   1.7   0.8
  solid_a0_p15             0.0   0.0   0.0

### 29 px: 757 probes, 143 lost, face 30.0 px, 57 shared settings
PRIMARY rank correlation of trained re-ID, LFW vs ChokePoint: 0.846 -> carry-over holds (rule >= 0.8)
detection rate: LFW mean 0.661, ChokePoint mean 0.044, rank correlation 0.958
tuned (39 settings) arcface : frame clear 0.6 trained 3.2, track trained 4.2
tuned (39 settings) facenet : frame clear 0.1 trained 0.4, track trained 0.8
tuned (39 settings) sface   : frame clear 0.1 trained 1.3, track trained 1.8
tuned settings detection rate: ChokePoint 0.030, LFW 0.834
audit rows (detected %, ArcFace frame trained %, LFW detected %):
  gaussian_a101_p15        0.0   0.0   0.0
  gaussian_a151_p15        0.0   0.0   0.0
  gaussian_a31_p15         0.0   0.0  38.3
  gaussian_a45_p15         0.0   0.2   0.9
  gaussian_a75_p15         0.0   0.1   0.0
  gaussian_r100_p15        0.0   0.0  46.1
  gaussian_r30_p15        57.9  62.1  99.3
  gaussian_r50_p15        18.6  19.6  97.7
  pixelate_a12_p15         0.0   0.7   0.0
  pixelate_a16_p15         0.0   0.1   0.0
  pixelate_a25_p15         0.0   0.1   0.0
  pixelate_a8_p15          0.0   0.5   1.3
  pixelate_r12_p15        52.6  57.6  98.4
  pixelate_r3_p15          0.0   0.1   0.0
  pixelate_r4_p15          0.0   0.6   3.7
  pixelate_r6_p15          0.3   0.5  54.2
  pixelate_r8_p15          2.0   3.2  78.5
  solid_a0_p15             0.0   0.0   0.0
```
