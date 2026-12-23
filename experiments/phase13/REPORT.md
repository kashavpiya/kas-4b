# Phase 13 single-pass layout results

**Keep the current inline layout.** Adding one newline before the first option improved targeted first-slot accuracy by 4.34 percentage points (95% interval +1.36 to +7.35). Accuracy in conventional A–D order fell by 1.24 points (−2.58 to +0.09). The interval includes zero, but the [frozen rule](README.md) required a nonnegative point estimate. Four of five checks passed.

## Targeted adapters

The first slot is averaged over all correct letters. Overall accuracy includes every letter and position combination. Conventional accuracy restricts the display to A–D order. Times are warm batch-one model milliseconds including synchronization and excluding tokenization.

| Layout | First slot | Later slots | Overall | Conventional | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Inline | 47.95% | 68.62% | 63.45% | 65.36% | 65.96 | 69.18 |
| Newline before first | 52.29% | 68.28% | 64.28% | 64.12% | 66.84 | 69.34 |
| One option per line | 56.80% | 67.96% | 65.17% | 66.46% | 67.76 | 69.70 |

The single newline improved overall numerical accuracy from 54.73% to 55.77% and verbal accuracy from 72.16% to 72.79%. Mean time increased 1.3%. First-slot accuracy increased more on numerical items (+7.81 points) than verbal items (+0.87).

## Exploratory alternative

One option per line increased first-slot accuracy by 8.85 points (+5.06 to +12.64) and overall accuracy by 1.72 points (+0.11 to +3.32). The conventional change was +1.10 points (−0.78 to +3.07). Mean latency rose 1.80 ms, about 2.7%. Numerical first-slot accuracy remained low at 37.56%, up from 25.41%. Verbal first-slot accuracy reached 76.04%, up from 70.49%.

| Conventional accuracy | Inline | Newline before first | One option per line |
|---|---:|---:|---:|
| Starting | 67.62% | 61.00% | 64.58% |
| Control | 67.88% | 67.01% | 70.05% |
| Targeted | 65.36% | 64.12% | 66.46% |

The single newline reduced conventional accuracy in all three conditions. The per-line layout also reduced conventional accuracy for starting adapters. Treat per-line results as a hypothesis for fresh validation. Use conventional A–D accuracy as the primary endpoint and retain first-slot and later-slot checks before changing the engine.

## Verification and limits

The 48 problems covered four arithmetic and four verbal families, six items per family. For every problem, the parsed prompt content and option order matched across layouts. Each of the nine adapters scored 2,304 prompts for 20,736 timed predictions. A separate calculation confirmed all seed-level group accuracies and mean latencies. The full suite passed 117 tests.

The bootstrap averaged seeds and matched rotations within problem and resampled problems within family 10,000 times. Intervals condition on the fitted adapters and synthetic families. The conventional subset is smaller than the full grid. Secondary intervals are exploratory. No training, locked evaluation or runtime change occurred.

[Full results and score hashes](results.json)
