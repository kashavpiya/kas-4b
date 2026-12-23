# Kas-4B v2 Phase 2 paired replication

## Ordinary repeated CommonsenseQA

Mixed training improved Qwen3 accuracy on all three seeds. Its mean gain was small (+1.67 percentage points), with a lower confidence bound just above zero. Qwen3.5 averaged no change. The evidence supports keeping exact repetition at inference and testing mixed training further where labels change.

Each table reports exact and mixed training accuracy averaged over seeds, followed by mixed minus exact in percentage points. Seed 2512 was the Qwen3 pilot. Follow-up averages use only 2513 and 2514. SD measures variation among three seed effects.

200 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 76.17 | 77.83 | 1.50 | 3.00 | 0.50 | 1.75 | 1.67 | 0.17 to 3.33 | 1.26 |
| Qwen3.5 | 80.17 | 80.17 | 0.50 | 0.50 | -1.00 | -0.25 | 0.00 | -1.50 to 1.33 | 0.87 |

## CommonsenseQA · Remapped

200 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 35.33 | 67.17 | 34.50 | 25.00 | 36.00 | 30.50 | 31.83 | 25.50 to 38.17 | 5.96 |
| Qwen3.5 | 40.17 | 64.17 | 23.50 | 17.00 | 31.50 | 24.25 | 24.00 | 18.50 to 29.83 | 7.26 |

## CommonsenseQA · Stale-label predictions after remapping (lower is better)

200 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 47.67 | 11.67 | -39.50 | -27.50 | -41.00 | -34.25 | -36.00 | -42.33 to -29.83 | 7.40 |
| Qwen3.5 | 44.00 | 19.00 | -25.50 | -18.50 | -31.00 | -24.75 | -25.00 | -31.00 to -19.33 | 6.26 |

## Synthetic two-tool selection without abstention · Ordinary

100 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 | 0.00 |
| Qwen3.5 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 | 0.00 |

## Synthetic two-tool selection without abstention · Remapped

100 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 7.67 | 64.67 | 64.00 | 37.00 | 70.00 | 53.50 | 57.00 | 48.67 to 64.67 | 17.58 |
| Qwen3.5 | 48.00 | 99.67 | 50.00 | 52.00 | 53.00 | 52.50 | 51.67 | 42.33 to 61.00 | 1.53 |

## Synthetic two-tool selection without abstention · Stale-label predictions after remapping (lower is better)

100 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 92.33 | 35.33 | -64.00 | -37.00 | -70.00 | -53.50 | -57.00 | -64.67 to -48.67 | 17.58 |
| Qwen3.5 | 52.00 | 0.33 | -50.00 | -52.00 | -53.00 | -52.50 | -51.67 | -61.00 to -42.33 | 1.53 |

## Balanced retrieval positions · Ordinary

214 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 88.63 | 89.10 | 0.47 | 0.00 | 0.94 | 0.47 | 0.47 | -1.25 to 2.18 | 0.47 |
| Qwen3.5 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 | 0.00 |

## Balanced retrieval positions · Remapped

214 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 41.43 | 66.36 | 19.16 | 23.36 | 32.24 | 27.80 | 24.92 | 19.78 to 30.22 | 6.68 |
| Qwen3.5 | 97.82 | 98.13 | 0.47 | 0.00 | 0.47 | 0.23 | 0.31 | -1.09 to 1.71 | 0.27 |

## Balanced retrieval positions · Stale-label predictions after remapping (lower is better)

214 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 44.39 | 13.71 | -30.37 | -27.10 | -34.58 | -30.84 | -30.69 | -36.29 to -25.23 | 3.75 |
| Qwen3.5 | 2.18 | 1.40 | -0.94 | -0.47 | -0.94 | -0.70 | -0.78 | -2.02 to 0.00 | 0.27 |

## Exploratory boundary stress · Ordinary

96 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 87.50 | 89.24 | 6.25 | -5.21 | 4.17 | -0.52 | 1.74 | -1.39 to 5.21 | 6.10 |
| Qwen3.5 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 | 0.00 |

## Exploratory boundary stress · Remapped

96 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 43.75 | 79.17 | 36.46 | 28.12 | 41.67 | 34.90 | 35.42 | 26.74 to 44.10 | 6.83 |
| Qwen3.5 | 97.57 | 100.00 | 3.12 | 2.08 | 2.08 | 2.08 | 2.43 | 0.00 to 5.90 | 0.60 |

## Exploratory boundary stress · Stale-label predictions after remapping (lower is better)

96 questions per adapter

| Model | Exact % | Mixed % | 2512 | 2513 | 2514 | Follow-up | Mean | 95% CI | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 40.97 | 6.60 | -34.38 | -30.21 | -38.54 | -34.38 | -34.37 | -43.06 to -26.04 | 4.17 |
| Qwen3.5 | 2.43 | 0.00 | -3.12 | -2.08 | -2.08 | -2.08 | -2.43 | -5.90 to 0.00 | 0.60 |

## Interpretation and scope

Both models gained remapped accuracy on every seed and selected the old label less often. This is the clearest replicated benefit. Ordinary accuracy gains did not generalize across architectures. The synthetic tool task measures forced selection only. Boundary stress is exploratory and separate from balanced retrieval.

The paired bootstrap averaged within-question differences over seeds before resampling questions 10,000 times. Intervals condition on these fitted seeds and do not capture uncertainty over new training runs. Treat secondary comparisons as descriptive. The models used 592 matched exposures and 37 optimizer steps per adapter, with different tokenizers and adapter parameter counts. These are local results on fixed evaluation maps. No leaderboard claim is warranted.

All 12 adapters passed hash, configuration and finite-weight checks. Reloading each reproduced the first CommonsenseQA item's gold probability exactly for all four prompt formats. The 7,320 records cover 29,280 scored prompts. All 82 tests passed. See gate4_replication.json for additional metrics and adapter hashes.

Next, preregister an independent replication with more seeds and fresh development questions before changing the default training recipe. Keep the locked evaluation sealed.
