# Kas-4B v2 model selection

**Keep Kas-4B v1 as the release baseline.** Carry Qwen3.5 targeted forward as the research candidate. It led the four v2 recipes on the prespecified equal-weight ranking but failed the primary superiority check on fresh items. Do not replace the current engine, publish weights or scale this recipe yet.

## Head-to-head results

All candidates used inline JSON, conventional option order, exact repetition and allowed-label scoring. All v2 figures average three final checkpoints. Each v1 row represents a single frozen checkpoint. Times are mean warm MLX model milliseconds per item.

| Condition | Fresh CommonsenseQA, 160 | Mean ms | Reused MMLU, 128 | Mean ms |
|---|---:|---:|---:|---:|
| Kas v1 stored precision | 73.13% | 79.4 | 69.53% | 102.9 |
| Kas v1 four-bit linear layers | 77.50% | 64.3 | 69.53% | 91.5 |
| Qwen3 mixed | 75.83% | 72.1 | 64.32% | 103.9 |
| Qwen3.5 starting | 75.63% | 77.1 | 68.75% | 108.5 |
| Qwen3.5 control | 74.58% | 77.1 | 71.88% | 108.5 |
| Qwen3.5 targeted | 73.75% | 75.5 | 74.48% | 106.5 |

The targeted candidate averaged 118 correct responses out of 160 versus 117 for native v1. The paired difference was +0.625 percentage points (95% interval −5.00 to +6.46). Individual seed differences were −1.25, +1.25 and +1.88 points. The candidate trailed four-bit v1 by 3.75 points (−9.79 to +2.50). Four-bit v1 led the fresh panel and was fastest on both, but its own accuracy difference versus native v1 also included zero. Preserve it as a deployment comparison.

Targeted led native v1 on the reused MMLU panel by 4.95 points (−7.04 to +17.45). The two-point regression tolerance and 1.25× mean latency ceiling passed. Mean time ratios were 0.95× and 1.04×. Tail latency warrants separate checks. Targeted p95 on MMLU was 195.5 ms versus 170.1 ms for native v1.

## Probability quality

| Cohort | Native v1 Brier / log loss | Targeted Brier / log loss |
|---|---:|---:|
| Fresh CommonsenseQA | 0.351 / 0.663 | 0.367 / 0.774 |
| Reused MMLU | 0.414 / 0.879 | 0.322 / 0.602 |

Lower is better for both scores. The targeted candidate assigned worse probabilities on the fresh panel despite a small accuracy gain. Keep probability quality in the next decision rule. The unrefined Qwen3.5 parent also beat the targeted continuation on fresh accuracy. The descriptive ranking depends on including MMLU.

## Checks and scope

The local v1 weight SHA-256 matched the pinned release. All 12 v2 adapter hashes were checked. Fourteen runs produced 4,032 predictions. Source-key accuracy and mean times were independently recalculated. All 1,152 Qwen3.5 MMLU probability vectors matched Phase 14's repeated inline outputs exactly. The test suite passed 123 tests.

The fresh items had unused concepts after ID, group and lexical screening. Earlier pretraining and v1 training overlap are unknown. Bootstrap intervals pair responses within question across models, average over fitted seeds and resample questions, with an additional subject level for MMLU. Native v1 and v2 differ in architecture, weights, tokenizer or precision. These contrasts estimate local system performance, not the causal effect of training. No production-runtime, locked or official evaluation occurred.

[Protocol](README.md) · [All measurements](results.json) · [Evidence across phases](EVIDENCE.md) · [Training and release roadmap](ROADMAP.md)
