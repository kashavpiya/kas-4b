# Phase 9 transfer results

**Defer scaling.** The targeted adapters answered both questions correctly in 43.92% of new scenarios, compared with 41.15% for the equal-example control and 37.85% for the starting adapters. Both paired intervals include zero. The [advance criteria](README.md) require both lower bounds above zero.

| Paired accuracy contrast | Mean difference | 95% interval | Range after omitting one family |
|---|---:|---:|---:|
| Targeted minus control | +2.78 pp | −3.47 to +9.72 | +0.79 to +3.97 |
| Targeted minus starting | +6.08 pp | −1.74 to +14.06 | +3.57 to +8.33 |

The Phase 8 targeted advantage over control was 17.19 points within the training generator families. The smaller estimate here comes from a different set of tasks. Removing playlist order reduced the lead over control to 0.79 points. No single omission reversed its sign.

| Seed | Starting | Control | Targeted |
|---|---:|---:|---:|
| 2512 | 70/192 | 77/192 | 80/192 |
| 2513 | 75/192 | 86/192 | 86/192 |
| 2514 | 73/192 | 74/192 | 87/192 |

## Where performance varied

| Both correct | Starting | Control | Targeted |
|---|---:|---:|---:|
| Decisions overall | 58.68% | 60.42% | 68.75% |
| Crew membership | 100.00% | 100.00% | 100.00% |
| Voting rules | 34.72% | 54.17% | 58.33% |
| Playlist order | 68.06% | 62.50% | 79.17% |
| Possession transfers | 31.94% | 25.00% | 37.50% |
| Quantitative overall | 17.01% | 21.88% | 19.10% |
| Clock arithmetic | 26.39% | 19.44% | 16.67% |
| Fares | 16.67% | 20.83% | 20.83% |
| Pace | 19.44% | 26.39% | 23.61% |
| Mixtures | 5.56% | 20.83% | 15.28% |

Targeted accuracy on first and second instructions was 69.97% and 59.03%, versus 68.23% and 53.99% at the start. Both and the quantitative aggregate cleared the regression tolerances. The clock decline merits a separate check. Paired accuracy on targeted adapters was 38.89% with an irrelevant negative sentence and 48.96% without. These blocks contain different scenarios, so this comparison cannot isolate the effect of wording.

## Limits and next experiment

All 384 keys were checked against the displayed text and all 3,456 saved predictions were verified. Accuracy counts were also reconstructed from the probability vectors. Intervals average within scenario across the three fitted seeds and resample eight families then 24 scenarios per selected family 10,000 times. The small number of synthetic families limits precision. These tasks were authored within the project. No locked data, new training or external scoring was used.

Before training again, run a paired diagnostic that changes one feature at a time on the same underlying quantitative problems. Compare a direct calculation with answer selection, swap the requested direction, and vary units or distracting text separately. Use fresh examples and keep Phase 9 out of training.

[Per-seed scores, sensitivity estimates and file hashes](results.json)
