# Phase 5 selective rereading results

**Keep single reading as the baseline.** With mixed Qwen3.5 training, the frozen margin rule scored 0.49 percentage points below expected random routing at the same reread rate (paired 95% interval −4.14 to +2.58 points). It also scored 0.56 points below single reading and took 26% longer. The rule missed two of the three [criteria](README.md).

## Primary development comparison

Accuracy and mean warm latency on 120 fresh MMLU validation questions across 12 subjects. Seeds 2512, 2513 and 2514 share questions. Random results are expectations over uniform subsets matching each seed's selected count.

| Policy | Mixed accuracy | Mixed ms | Exact accuracy | Exact ms |
|---|---:|---:|---:|---:|
| Single | 76.11% | 75.26 | 76.94% | 74.95 |
| Direct repeated prompt | 75.83% | 112.90 | 76.11% | 112.52 |
| Selective | 75.56% | 94.65 | 77.22% | 92.83 |
| Random | 76.05% | 95.01 | 76.80% | 93.13 |

The cutoff of 0.182228 came from Phase 4 first-read margins. Mixed adapters routed 63 of 360 question-seed pairs (17.5%), correcting six errors and introducing eight. Exact adapters routed 58, correcting seven and introducing six. The exact control's selective advantage over random was +0.42 points (−2.56 to +3.67). Intervals use 10,000 paired resamples of subjects then items, conditional on the three seeds.

## Separate CommonsenseQA check

On 64 additional questions, mixed selective reading improved from 73.96% single to 77.08% and beat expected random by 2.29 points. Direct repetition reached 79.17%. Exact selective reading improved from 71.88% to 77.08%, beating random by 4.20 points. Direct repetition reached 78.13%. Treat these as exploratory. The primary result does not support a general routing benefit.

## Scope and next step

Offline replay used 2,208 verified outputs from six existing adapters. Selective and random timings include the first pass and, when routed, a fresh repeated prompt. Direct repetition uses only the repeated prompt. Timings exclude tokenization and routing overhead. New subjects still share a public source and pretraining overlap is unknown.

Keep routing disabled. Before proposing a new rule, examine why a second read overturns correct answers on some subjects using the saved development predictions. Reserve fresh data for any subsequent comparison. No training, deployment or locked evaluation occurred.

[Per-seed results and timings](results.json)
