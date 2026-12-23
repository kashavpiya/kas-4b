# Phase 14 conventional layout validation

**Retain inline formatting.** On fresh subjects, one option per line improved targeted single-read accuracy by 1.04 percentage points (paired 95% interval −2.86 to +5.47). The interval includes zero. The first-position and repeated-format point estimates also declined. Two of five [prespecified checks](README.md) passed, covering later positions and model latency.

## Results on 128 fresh validation questions

| Qwen3.5 adapter | Prompt | Inline | Per line | Difference, pp | 95% interval, pp |
|---|---|---:|---:|---:|---:|
| Targeted | Single | 67.71% | 68.75% | +1.04 | −2.86 to +5.47 |
| Targeted | Repeated | 74.48% | 71.88% | −2.60 | −7.29 to +1.56 |
| Starting | Single | 64.84% | 66.15% | +1.30 | −3.13 to +5.99 |
| Starting | Repeated | 68.75% | 68.23% | −0.52 | −5.21 to +5.21 |
| Control | Single | 66.93% | 67.71% | +0.78 | −2.86 to +4.69 |
| Control | Repeated | 71.88% | 69.79% | −2.08 | −6.77 to +2.60 |

For the targeted single-read comparison, per-line formatting repaired 13 answers and damaged nine over 384 paired question-seed observations. Gains were +0.78, +0.78 and +1.56 points across seeds 2512–2514. With repeated prompts it repaired nine and damaged 19. The point estimate declined on all three seeds, but the interval also includes zero. The two prompt modes differ in instruction wording as well as repetition. This comparison does not isolate the effect of repeating a prompt.

## Position and cost

On the 30 questions with A correct, targeted single-read accuracy changed from 71.11% to 70.00%. On the other 98, it rose from 66.67% to 68.37%. The original source order was retained. Different questions contribute to each group, so these figures cannot isolate a positional effect. The earlier synthetic first-slot gain did not carry over to this sample.

| Targeted prompt | Inline mean / p95 ms | Per-line mean / p95 ms |
|---|---:|---:|
| Single | 78.00 / 128.62 | 79.53 / 127.94 |
| Repeated | 109.71 / 201.99 | 111.84 / 204.49 |

Mean model time increased about 2% in both modes. Measurements cover warmed batch-one MLX inference with output synchronization, excluding tokenization.

## Scope and decision

The 16 MMLU validation subjects were unused in Phases 3–5. Eight questions per subject passed the existing lexical screen. The source is shared with earlier development work and pretraining exposure is unknown. The bootstrap averaged paired differences across seeds per item, then resampled subjects and items 10,000 times. Intervals condition on the fitted adapters.

All nine adapter hashes matched. The 4,608 timed predictions were checked against source labels and mean times independently. All 120 tests passed. The repeated comparison reproduced Kas Engine's default prompt format on local Qwen3.5 adapters. The shipped Qwen3 model and runtime were not tested. No integration change, training or locked evaluation occurred.

Close the layout experiment. Any future release decision should benchmark the intended deployment model and runtime on an independent development set with frozen criteria.

[Per-seed and subject results, hashes and decision checks](results.json)
