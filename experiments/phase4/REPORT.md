# Qwen3.5 matched reading results

**Keep single reading as the lower-cost baseline.** Repetition improved mixed-adapter accuracy by 2.43 percentage points, but the paired 95% interval spans −2.08 to +7.29 points. The [decision rule](README.md) required a gain of at least one point and an interval above zero. Defer promotion and training scale-up.

## Accuracy and cost

Results on 192 MMLU validation questions across 12 subjects. Each adapter answered the same questions with identical instructions and final labels. Latency in milliseconds covers warm batch-one MLX inference and answer softmax, excluding tokenization.

| Training | Reads | Accuracy | Median ms | p95 ms | Brier | Log loss | Calibration error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 1 | 71.01% | 70.7 | 98.4 | 0.342 | 0.624 | 6.80% |
| Mixed | 2 | 73.44% | 99.2 | 163.9 | 0.329 | 0.603 | 7.57% |
| Exact | 1 | 70.14% | 70.2 | 98.2 | 0.343 | 0.624 | 7.58% |
| Exact | 2 | 72.57% | 98.4 | 162.5 | 0.329 | 0.603 | 8.70% |

For mixed training, repetition fixed 36 errors and introduced 22 across 576 paired question-seed observations. Median latency rose 40% and p95 rose 67%. Brier score and log loss improved, while ten-bin expected calibration error worsened. These measures capture different aspects of probability quality. All three favor smaller values.

| Repeated minus single, percentage points | 2512 | 2513 | 2514 | Mean | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Mixed | +1.04 | +1.56 | +4.69 | +2.43 | −2.08 to +7.29 |
| Exact | +2.60 | +2.60 | +2.08 | +2.43 | −2.08 to +7.47 |

The bootstrap averaged paired differences over seeds before resampling subjects and then questions 10,000 times. Intervals condition on these fitted seeds. The subjects are new to this development sequence but share a source. Pretraining exposure is unknown. Different subjects preclude a direct comparison with Phase 3 headline accuracy.

## Separate CommonsenseQA check

On 64 additional questions, mixed accuracy rose from 64.06% to 68.23% and exact accuracy from 62.50% to 67.71%. This exploratory sample does not change the primary decision.

## Next experiment

Test whether a low first-read probability margin can identify useful second reads. Choose a threshold on development data and freeze it before evaluation on fresh items. Compare single, always-repeat, selective and random routing at matched second-read rates. Include both inference passes in selective latency. Keep the locked evaluation sealed.

All six saved adapter hashes matched. Checks covered 256 questions × 6 adapters × 2 formats = 3,072 predictions, including prompt bodies, answer keys, probability vectors and paired counts. See [aggregate results](results.json) for subject effects and calibration bins.
