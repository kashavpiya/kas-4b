# Phase 11 arithmetic and position results

**Test computation support on fresh problems.** For targeted adapters, displaying the correct result alongside each expression increased accuracy from 67.01% to 90.28%. The paired gain was 23.26 percentage points (95% interval 16.84 to 30.03), clearing the [diagnostic criterion](README.md). The gain was positive on all three seeds (+22.40, +23.44 and +23.96 points). This measures the value of supplying correct arithmetic externally. No adapter generated the intermediate results.

## Accuracy and consistency

All entries are percentages. All correct requires four correct answers across cyclic positions. Stable means selecting the same physical length in all four. Disagreement is the fraction of the six rotation pairs selecting different lengths. Values are averaged over all seeds and sets.

| Adapter | Display | Accuracy | All correct | Stable | Stable wrong | Disagreement |
|---|---|---:|---:|---:|---:|---:|
| Starting | Expression | 72.74 | 34.03 | 37.50 | 3.47 | 34.26 |
| Control | Expression | 68.06 | 26.39 | 27.78 | 1.39 | 41.09 |
| Targeted | Expression | 67.01 | 24.31 | 25.69 | 1.39 | 45.25 |
| Starting | Annotated | 93.40 | 73.61 | 73.61 | 0 | 13.19 |
| Control | Annotated | 93.40 | 73.61 | 73.61 | 0 | 13.19 |
| Targeted | Annotated | 90.28 | 61.81 | 61.81 | 0 | 19.21 |
| Starting | Result only | 99.13 | 96.53 | 96.53 | 0 | 1.74 |
| Control | Result only | 98.09 | 92.36 | 92.36 | 0 | 3.82 |
| Targeted | Result only | 95.83 | 84.03 | 84.03 | 0 | 8.10 |

The starting adapters had higher single-pass accuracy than the targeted adapters in every format. For targeted adapters, removing the expression after supplying its result added 5.56 points (2.78 to 8.33). Annotation improved performance most for division (+37.50 points) and least for subtraction (+4.17). Only 12 sets represented each operation.

## Targeted accuracy by correct answer position

| Display | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| Expression | 32.64% | 60.42% | 88.19% | 86.81% |
| Annotated | 62.50% | 99.31% | 100.00% | 99.31% |
| Result only | 84.03% | 99.31% | 100.00% | 100.00% |

Every correct value appeared once at every position. The first position remained weakest even with results supplied. The design couples label and position, so it cannot distinguish letter preference from display order.

## Exploratory rotation average

After seeing the position effect, we aligned the four saved probability vectors by physical length, averaged them and picked the highest mean. On expressions, accuracy reached 79.17% starting, 81.25% control and 81.94% targeted. All three reached 100% on both supplied formats in this sample. There were no ties. The four-pass rule eliminates dependence on the initial cyclic shift by construction. It costs four model evaluations and was explored on the same data. These results do not establish a deployment benefit.

## Scope and next step

The analysis used 48 fresh value sets, 576 prompts per adapter and 5,184 predictions. We reconstructed accuracy and stability directly from saved probabilities. The bootstrap sampled sets within operation 10,000 times, keeping rotations and fitted seeds paired. New sets excluded exact Phase 10 expression strings and result combinations. Multiplication allowed factors through 20. This screen covers positive integers, one comparison instruction and four cyclic orders. Secondary estimates are exploratory.

Next, preregister a fresh comparison of one, two and four passes with semantic alignment, measuring latency and accuracy. Independently vary label identities and display order to determine whether the first-position weakness follows the letter or the slot. Retain the starting adapters as a baseline and defer scaling.

[Full metrics](results.json) · [Exploratory rotation averages](ensemble.json)
