# Kas 4B · v1 versus v2 at 4,008 examples

Local MLX evaluation · 24 December 2026 · 1,000 four-option validation questions

**Keep v1 at its original temperature.** It led on all four sources and had the lowest log loss and Brier score. Scaling improved v2 log loss but left it underconfident. The synthetic 4,008 accuracy lead did not transfer to this sample.

## Model comparison

| Model | Accuracy | Confidence | Log loss | Brier | ECE | Errors above 95% confidence |
|---|---:|---:|---:|---:|---:|---:|
| v1 raw | 85.2% | 87.9% | 0.429 | 0.219 | 3.7% | 10 |
| v1 calibrated | 85.2% | 72.1% | 0.495 | 0.240 | 13.1% | 0 |
| v2 raw | 82.7% | 94.8% | 0.727 | 0.286 | 12.1% | 67 |
| v2 calibrated | 82.7% | 71.9% | 0.544 | 0.261 | 11.3% | 0 |

Confidence is the mean probability assigned to the winning option. Lower log loss, multiclass Brier score and expected calibration error (ECE, ten equal-width bins) are better. Each model used a single forward pass per item. Temperature scaling used those logits and preserved every predicted answer.

## Paired results

v1 alone was correct on 67 questions. The 4,008 adapter alone was correct on 42.

| Calibrated v2 minus calibrated v1 | Difference | Paired 95% interval |
|---|---:|---:|
| Accuracy (percentage points) | -2.500 | -4.500 to -0.498 |
| Log loss | +0.049 | +0.027 to +0.071 |
| Brier score | +0.021 | +0.008 to +0.034 |

Intervals use 10,000 paired bootstrap resamples within sources, preserving the sample mix. They describe item uncertainty on this panel and exclude training variation.

| Source | Questions | v1 accuracy | v2 accuracy | v1 calibrated loss | v2 calibrated loss |
|---|---:|---:|---:|---:|---:|
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge) | 200 | 88.0% | 85.0% | 0.441 | 0.481 |
| [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy) | 200 | 97.0% | 95.5% | 0.215 | 0.268 |
| [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454/main) | 200 | 84.5% | 81.0% | 0.503 | 0.583 |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag/tree/218ec52e09a7e7462a5400043bb9a69a41d06b76/data) | 400 | 78.2% | 76.0% | 0.657 | 0.695 |

## Local latency

| Model | Mean | Median | p95 |
|---|---:|---:|---:|
| v1 | 123.0 ms | 88.3 ms | 229.5 ms |
| 4008 | 129.7 ms | 94.1 ms | 237.3 ms |

Warm single-request time covers the MLX forward pass through the four answer logits. It excludes loading, tokenization, temperature scaling and network time. V1 was merged and ran first. V2 used a separate LoRA adapter. These timings describe this Mac and software configuration.

## Protocol and limits

Both candidates received the same repeated JSON prompts and answer labels in identical order. We checked token hashes for every pair. Temperatures were fitted on the same 400 MMLU items before evaluation (v1 2.087, v2 3.496). The sample uses public validation splits screened for shared six-word sequences against project training and prior evaluation data. The screen cannot rule out paraphrases or base-model pretraining exposure. We used one example per source group, preserved option order and counted each item equally.

These are local development results on science and everyday reasoning. They do not measure tools, code, preference decisions or the official Decision Index score. The locked final evaluation remains sealed.

[Machine-readable results](headtohead_results.json) · [Sampling and inference](headtohead.py) · [Analysis](headtohead_report.py)
