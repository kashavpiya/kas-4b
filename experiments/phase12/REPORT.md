# Phase 12 position and inference costs

**Keep single-pass inference as the baseline.** Two opposite rotations scored 65.28% on targeted adapters, up 4.34 points from one pass. The paired 95% interval spans −1.65 to +9.98 points. The clearest finding is that accuracy falls when the correct value appears first, even after balancing letter identities.

## Separating position from letter

On targeted adapters, the first slot trailed the mean of the other slots by 40.92 points (95% interval −49.16 to −32.63). Averaging over positions, A led the mean of B–D by 12.89 points (+8.60 to +17.41). Every letter performed worst in the first slot. The results undermine the explanation that the model simply avoids A.

| Correct slot | A | B | C | D | Overall |
|---|---:|---:|---:|---:|---:|
| First | 38.54% | 13.43% | 20.25% | 37.85% | 27.52% |
| Second | 63.54% | 52.08% | 41.32% | 36.81% | 48.44% |
| Third | 89.24% | 79.86% | 78.47% | 89.12% | 84.17% |
| Fourth | 80.21% | 72.92% | 63.08% | 74.65% | 72.71% |
| Overall | 67.88% | 54.57% | 50.78% | 59.61% | |

Starting and control adapters also showed first-slot deficits of 29.24 and 30.46 points. Slot and letter were balanced by crossing four cyclic value orders with four cyclic key orders. Changing key order also changes the surrounding sequence. The grid describes behavior on these prompts and cannot establish a causal mechanism.

## Pass comparison with conventional A–D order

| Adapter | One pass | Two passes | Four passes | Two minus one, 95% interval |
|---|---:|---:|---:|---:|
| Starting | 64.67% | 66.32% | 67.36% | −2.52 to +5.64 pp |
| Control | 62.15% | 66.32% | 68.06% | −1.56 to +9.46 pp |
| Targeted | 60.94% | 65.28% | 63.19% | −1.65 to +9.98 pp |

The targeted two-pass estimate exceeded four passes by 2.08 points (−3.82 to +7.64). The lower endpoint missed the prespecified −3 point floor. The two-pass gain was 192% of the small four-pass gain, an unstable ratio because the four-pass interval also crosses zero. Across starting and control adapters, two passes recovered 61% and 71% of the observed four-pass gains.

| Targeted model time | Mean | p95 |
|---|---:|---:|
| One pass | 65.5 ms | 69.5 ms |
| Two passes | 131.1 ms | 136.4 ms |
| Four passes | 262.2 ms | 272.6 ms |

Only the cost condition passed. The 50% mean ratio follows by construction from summing the same measured warm batch-one passes over balanced starts. Times exclude tokenization and aggregation. No end-to-end speedup was measured.

## Verification and limits

The run produced 6,912 timed predictions from 48 new expression sets, 16 letter and slot combinations, and nine adapters. A separate calculation aligned literal expression text and verified every grid cell, per-seed accuracy and mean cost. The full suite passed 114 tests. Intervals resampled sets within each operation 10,000 times with rotations and seeds kept together. Small synthetic sets and cyclic orders limit generalization. No training or locked evaluation occurred.

Next, compare single-pass layouts on fresh items with a fixed model. Test whether placing a clear boundary before the first option improves its accuracy without reducing overall accuracy. Include numerical and non-numerical decisions to check generalization. Defer scaling and runtime changes.

[Protocol](README.md) · [Full results](results.json)
