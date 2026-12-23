# Phase 10 quantitative diagnostics

**Prioritize comparing arithmetic expressions and keeping choices stable across option order.** The targeted adapters selected the greatest length 94.44% of the time with values supplied and 68.40% with equivalent expressions. The paired advantage of supplying values was 26.04 percentage points (95% interval 12.85 to 40.28). This meets the [diagnostic criterion](README.md). The expressions also change notation and prompt length, so the gap cannot be attributed solely to calculation.

## Single-read accuracy

| Probe | Starting | Control | Targeted |
|---|---:|---:|---:|
| Greatest supplied value | 95.83% | 97.22% | 94.44% |
| Greatest expression | 72.22% | 68.40% | 68.40% |
| Smallest expression | 76.74% | 74.65% | 75.35% |
| Greatest with unrelated number | 71.88% | 67.36% | 64.93% |
| Greatest after rotating options | 70.49% | 68.40% | 65.63% |
| Supplied with one unit conversion | 86.11% | 94.44% | 91.67% |
| Evaluate one expression and select | 77.43% | 80.90% | 82.29% |
| Copy a supplied result | 100.00% | 100.00% | 100.00% |

All questions used four choices. On targeted adapters, copying exceeded single-expression accuracy by 17.71 points (8.68 to 28.13). Targeted training improved single-expression accuracy descriptively over the starting adapters while greatest-expression accuracy fell. The single-expression task uses sorted numeric options and differs from the comparison format, so their difference does not isolate a reasoning step.

## Stability and instruction direction

Rotating options changed the selected physical length on 42.36% of targeted comparisons, versus 32.64% starting and 38.89% control. Aggregate accuracy shifted only −2.78 points (−21.53 to +16.67). Correct and incorrect switches can cancel. Irrelevant text changed 14.93% of targeted selections with an accuracy shift of −3.47 points (−8.33 to +1.39). Unit conversion shifted accuracy by −2.78 points (−12.50 to +4.17) relative to supplied values.

Targeted adapters changed their selection every time the requested direction reversed, yet only 50% of cases were correct in both directions. The smallest-minus-greatest contrast was +6.94 points (−11.46 to +25.69). A changed selection alone is weak evidence of understanding.

| Targeted accuracy | Addition | Subtraction | Multiplication | Division |
|---|---:|---:|---:|---:|
| Greatest expression | 69.44% | 73.61% | 63.89% | 66.67% |
| Both directions correct | 54.17% | 68.06% | 43.06% | 34.72% |
| One expression | 70.83% | 81.94% | 91.67% | 84.72% |

## Scope and next experiment

The 24 value blocks share results across four operations. The analysis resampled whole blocks 10,000 times after averaging paired differences over operations and three fitted seeds. Secondary comparisons are exploratory. Only 24 distinct value sets, positive integers, exact divisions and one unit pair were used. All 552 unique prompts per adapter passed key checks. The 4,968 saved predictions across nine adapters were checked against probabilities and option text. The full suite passed 106 tests.

Before scaling, use fresh values and compare three matched formats with identical positions and wording. Show expressions alone, expressions alongside computed results, or results alone. Rotate every option through every position and measure both accuracy and semantic consistency. Keep this diagnostic set out of training.

[Per-seed effects, block intervals and score hashes](results.json)
