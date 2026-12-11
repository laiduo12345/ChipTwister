# ChipTwister V7.5 evaluation report

V7.5 u360 was selected for release, after 60 rounds of targeted fine-tuning from V7 u300. Both checkpoints were evaluated on the original sealed deals. Returns are in big blinds per 100 hands (BB/100), with paired 95% confidence intervals. Positive returns favor the ChipTwister checkpoint.

## Sealed matches

The regular suite used 16,384 deals per opponent across 32 scenarios from heads-up to nine seats. The stress suite used 9,216 deals per opponent across 24 fixed public lines. Each deal was played in both seat assignments. Three fixed opponents and one earlier V7 checkpoint yielded 204,800 hands per window. The p-values in the table use two-sided paired tests with Holm correction within each suite.

| Suite | Opponent | V7 u300 BB/100 [95% CI] | V7.5 u360 BB/100 [95% CI] | u360 Holm p |
| --- | --- | ---: | ---: | ---: |
| Regular | Fullhouse | +12.27 [7.43, 17.36] | +12.71 [8.12, 17.34] | 0.0010 |
| Regular | Metacap | +11.54 [7.48, 15.63] | +12.59 [8.57, 16.46] | 0.0010 |
| Regular | V6 u280 | +10.95 [5.99, 16.00] | +14.80 [9.85, 19.76] | 0.0010 |
| Stress | Fullhouse | +8.79 [−0.59, 18.32] | +9.19 [0.10, 17.99] | 0.0913 |
| Stress | Metacap | +29.04 [19.16, 38.95] | +28.77 [19.27, 38.45] | 0.0010 |
| Stress | V6 u280 | +15.74 [5.94, 25.75] | +14.97 [4.88, 24.87] | 0.0095 |

A separate direct match against u300 used 51,200 hands. On the regular suite, u360 scored **+5.13 BB/100** (95% CI +2.49 to +7.80). The stress result against Fullhouse remained inconclusive after Holm correction.

## Targeted panels and invariants

The deep two-way panel used 818 roots. The low-to-mid stack-to-pot ratio (SPR) panel used 256. Each root was played with three shared random streams.

| u360 panel | Opponent | BB/100 [95% cluster CI] |
| --- | --- | ---: |
| High SPR, two-way | Fullhouse | +43.26 [−18.58, 103.93] |
| High SPR, two-way | Metacap | +129.85 [63.44, 198.31] |
| High SPR, two-way | V6 u280 | +70.56 [8.96, 133.09] |
| Low-to-mid SPR | Fullhouse | +93.96 [−17.61, 201.44] |
| Low-to-mid SPR | Metacap | +95.25 [10.16, 177.05] |
| Low-to-mid SPR | V6 u280 | +24.76 [−50.77, 97.01] |

The fine-tuning run accepted all 60 actor updates and recorded 245,760 unique new deals with zero overlap against the recorded exclusions. The final report recorded zero illegal actions, zero probability change in the private-information permutations, and zero net difference in the same-policy seat swaps. CPU single-decision p95 latency was 5.55 ms on the evaluation host. The fine-tuning retention gates passed. The original V7 milestone checklist still had four unmet items at u360 (32/36 passed).
