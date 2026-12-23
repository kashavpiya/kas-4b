# Phase 3 development results

**Defer scaling.** Qwen3.5 with mixed training ranked first at 83.33% ordinary repeated accuracy. Its advantage over Qwen3.5 with exact training was just one additional correct response across 384 question-seed observations. Both architectures fell short of the [frozen rule](README.md) requiring at least a one-point gain and a paired interval above zero.

## Ordinary repeated accuracy

Mixed minus exact training in percentage points on 128 MMLU validation questions. The paired 95% intervals resample eight subjects and then 16 items within each subject, conditional on the three fitted seeds.

| Model | Seed 2512 | 2513 | 2514 | Mean | 95% interval |
|---|---:|---:|---:|---:|---:|
| Qwen3 | +0.78 | +2.34 | −1.56 | +0.52 | −2.60 to +4.69 |
| Qwen3.5 | −0.78 | +0.78 | +0.78 | +0.26 | −1.30 to +2.34 |

## Robustness and latency

Accuracy, agreement and stale-label selection are percentages. Agreement compares final letters under ordinary and remapped repetition. Both correct requires a correct answer in each format. Brier is the mean sum of squared probability errors under ordinary repetition, lower is better.

| Model and training | Once | Ordinary | Remapped | Agreement | Both correct | Stale | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 exact | 72.14 | 76.30 | 37.76 | 43.23 | 32.03 | 46.35 | 0.372 |
| Qwen3 mixed | 72.14 | 76.82 | 61.20 | 69.27 | 56.25 | 20.83 | 0.353 |
| Qwen3.5 exact | 83.07 | 83.07 | 55.73 | 57.55 | 51.30 | 32.81 | 0.272 |
| Qwen3.5 mixed | 82.03 | 83.33 | 73.96 | 77.34 | 68.75 | 14.06 | 0.270 |

Mixed training raised remapped accuracy by 23.44 points on Qwen3 (95% interval 13.54 to 33.85) and 18.23 on Qwen3.5 (8.33 to 29.17). Ordinary repetition still outperformed remapping in every recipe. These secondary comparisons are exploratory.

| Model and training | Once median ms | Ordinary median ms | Ordinary p95 ms |
|---|---:|---:|---:|
| Qwen3 exact | 52.9 | 93.2 | 126.5 |
| Qwen3 mixed | 53.6 | 94.6 | 128.8 |
| Qwen3.5 exact | 53.8 | 94.9 | 129.8 |
| Qwen3.5 mixed | 54.1 | 96.0 | 130.5 |

Timing covers local warm MLX forward passes and answer softmax at batch one. Tokenization is excluded. Single-copy wording differs, and device load can change timing. A useful next comparison is single versus repeated reading with matched instructions on a larger independent development sample. Keep Qwen3.5 mixed as a candidate alongside the exact baseline.

## Separate CommonsenseQA check

On 16 extra concepts, ordinary accuracy was 89.58% exact and 87.50% mixed for Qwen3, and 85.42% for both Qwen3.5 recipes. This sample is too small for a reliable comparison.

## Scope and reproducibility

All 12 adapter hashes matched Phase 2. Checks covered 144 items × 12 adapters × 3 formats = 5,184 predictions, including item order, gold and stale indices, probability vectors and per-seed accuracy. These public development questions may have appeared in pretraining. Subjects share one source and each item has one fixed rotation. No locked evaluation or new training was used.

With the original local Phase 2 weights and development inputs, run the prepare step in the protocol, then run the following from the repository root.

```sh
.venv/bin/python -m experiments.phase3.score
.venv/bin/python -m experiments.phase3.report
```

[Aggregate results](results.json) include per-subject effects, leave-one-subject-out estimates and timing for each format. Raw data and weights stay local.
