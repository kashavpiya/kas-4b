# When confidence outpaces accuracy

## Synthetic fine-tuning and calibration in Kas-4B

Technical report · 24 December 2026 · Phase 16 · Exploratory study

### Abstract

We evaluated whether synthetic decision training could improve a 4B-parameter model's choices and probability estimates. A Qwen3-4B adapter trained on 4,008 examples reached 52.12% accuracy on a synthetic development panel, compared with 50.78% for Kas v1. On 1,000 external four-choice questions, the same adapter achieved 82.7% versus 85.2% for v1. The highest observed external accuracy among three v2 candidates was 83.2%. Temperature scaling reduced each v2 candidate's log loss but left all three underconfident on the external panel. A generator audit found that one rule using only the options solved 12,000 of the 50,000 generated training items. The evidence supports retaining the original v1 release. It does not identify a single cause for v2's weaker transfer.

## 1. Research question and decision

Kas returns a probability for every allowed answer. Correct choices and trustworthy probabilities both matter. We asked whether training on more synthetic decisions improved either outcome, whether development accuracy identified a candidate that generalized, and whether a single temperature transferred across task families.

The release decision was to **keep Kas v1 at temperature 1.0**. The study produced no new official benchmark score. We did not open the locked evaluation, submit a v2 model or change the release weights.

## 2. Experimental design

### Models and training

The [v1 data description](DATA.md) records 12,700 examples from 16 benchmark sources. The v2 study started from [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c). We trained rank-64 LoRA adapters with alpha 128 on query and value projections. AdamW used a learning rate of 0.0001, gradient clipping at 1.0 and up to 16 examples per update. Cross-entropy covered eligible answer labels at the last real prompt token. Training ran on an NVIDIA L4.

The shuffled pool contained 10,000 policy decisions, 8,000 tool choices, 8,000 workflow questions, 7,000 retrieval items, 6,000 arithmetic items, 6,000 code items and 5,000 review questions. The generator used seed 1616. Distinct prompt fingerprints do not guarantee independent reasoning tasks. For example, all packing questions used the same operation with different operands.

The ordinary inference prompt presents the same JSON payload twice. During v2 training, the first copy sometimes rotated the choices for eligible questions. The final mapping determined the answer. Training also included a reminder to use that mapping. Both candidates received identical repeated prompts without the reminder in the main evaluation.

### Data and roles

| Data | Size | Role |
|---|---:|---|
| Synthetic development | 2,688 | Checkpoint selection and stopping, with 336 blocks of eight related questions |
| MMLU validation | 400 | Fit a separate temperature for each model using the same questions |
| MMLU held-out subjects | 70 | Check temperature transfer to 15 subjects excluded from fitting |
| External validation | 1,000 | Compare frozen settings on four public sources |

The MMLU panel had already informed earlier analyses. The 70-item split is held out from fitting, but it is development evidence. The external sample comprised 200 [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) questions, 200 ARC-Easy questions, 200 [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) questions and 400 [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) completions. We used public validation splits, one item per source group, and screened question stems for six-word sequences shared with project data. This cannot rule out paraphrases or exposure during base-model pretraining. The sample mix gives HellaSwag 40% of the pooled result.

We first compared v1 with 4,008. We evaluated 3,512 and replayed 5,000 later on that same panel. The latter comparisons are exploratory. The [sampling code](experiments/phase16/headtohead.py) records revisions and filters. This is a project-specific four-choice test and does not cover production routing, tools or code execution.

### Metrics and uncertainty

The local MLX scorer read the four permitted label logits. Raw and scaled probabilities came from the same logits. For a temperature T greater than zero, the scorer computes softmax after dividing logits by T. We minimized mean log loss over 1,001 logarithmically spaced temperatures from 0.5 to 30. We checked that scaling left every top answer unchanged and that all candidates received identical token sequences.

Accuracy is the share of correct choices. Confidence is the mean winning probability. Log loss is the mean negative natural logarithm of the correct option's probability. Brier score sums squared errors over options and averages across questions. Expected calibration error (ECE) weights the absolute accuracy–confidence gap in each of ten equal-width bins by bin frequency. Lower values are better for the last three metrics. Mean confidence alone can hide offsetting errors.

We formed paired percentile intervals from 10,000 bootstrap resamples of questions within each external source, preserving source counts. These describe item variation conditional on this panel and these weights. They exclude training-seed variation and are unadjusted for checkpoint selection and multiple comparisons.

## 3. Results

### 3.1 Training did not produce a steady gain

| Original run | Correct out of 2,688 | Accuracy | Confidence | Raw log loss |
|---|---:|---:|---:|---:|
| 1,000 | 1,109 | 41.26% | 84.32% | 2.525 |
| 5,000 | 1,358 | 50.52% | 90.28% | 2.548 |
| 12,700 | 1,283 | 47.73% | 94.09% | 3.577 |
| 25,000 | 1,199 | 44.61% | 96.36% | 4.385 |

Between 5,000 and 25,000, accuracy fell 5.91 percentage points while mean confidence rose 6.08 points. We stopped after the second successive accuracy decline and worsening log loss. We therefore have no result for a full 50,000-example pass.

Two resumed runs sampled the training trajectory more frequently. The first restored the original 5,000 state and saved eight checkpoints through 9,000. The second restored 1,000 and saved eight through 5,000. The original and replayed 5,000 adapters differed on **446 answers (16.59%)** even though their accuracies differed by only 0.97 points. The replay recovered training state, but exact numerical reproducibility was not established. We do not know which operation caused the divergence. We label the replay **5,000*** throughout.

The [20-checkpoint trajectory](experiments/phase16/trajectory.json) shows why the aggregate needs context. Between the original 5,000 and 8,008, tool selection gained 52 correct answers while logic lost 34, quantity lost 25 and retrieval lost 13. Across all eight domains the net change was just four additional correct answers.

### 3.2 Development selection did not transfer

| Model | Synthetic | ARC-Challenge | ARC-Easy | OpenBookQA | HellaSwag | External pooled |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 50.78% | 88.0% | 97.0% | 84.5% | 78.25% | **85.2%** |
| 3,512 | 51.00% | 85.0% | 96.0% | 80.0% | 74.50% | 82.0% |
| 4,008 | **52.12%** | 85.0% | 95.5% | 81.0% | 76.00% | 82.7% |
| 5,000* | 51.49% | 85.0% | 96.5% | 80.0% | 77.25% | 83.2% |

Every selected v2 checkpoint beat v1 on the synthetic panel. V1 led on every external source. The external accuracy differences relative to v1 were −3.2 points for 3,512 (95% interval −5.3 to −1.1), −2.5 for 4,008 (−4.5 to −0.5), and −2.0 for 5,000* (−3.9 to 0.0). The last interval includes a tie. The 0.5-point advantage of 5,000* over 4,008 also had an interval spanning zero (−0.5 to +1.5).

### 3.3 Calibration helped v2 log loss but did not close the gap

| Model | Fitted T | Mean confidence, raw → scaled | Log loss, raw → scaled | Brier, raw → scaled | ECE, raw → scaled |
|---|---:|---:|---:|---:|---:|
| v1 | 2.087 | 87.89% → 72.05% | 0.429 → 0.495 | 0.219 → 0.240 | 3.67% → 13.15% |
| 3,512 | 3.288 | 94.22% → 71.80% | 0.701 → 0.550 | 0.292 → 0.266 | 12.22% → 11.45% |
| 4,008 | 3.496 | 94.77% → 71.94% | 0.727 → 0.544 | 0.286 → 0.261 | 12.07% → 11.32% |
| 5,000* | 3.029 | 93.83% → 72.07% | 0.616 → 0.532 | 0.268 → 0.254 | 10.67% → 11.13% |

The distinction between calibration sets matters. For 4,008, scaling brought mean confidence to 69.76% at 65.71% accuracy on 70 held-out MMLU items. On the 1,000 external questions, the same setting produced 71.94% confidence at 82.7% accuracy. A temperature that looked useful within MMLU made the model underconfident elsewhere.

On the external panel, scaling removed all 52 errors above 95% confidence for 5,000* by lowering those probabilities. The answers remained wrong. The reduction in extreme errors helped log loss even as ECE increased slightly. Against raw v1, scaled 5,000* still incurred 0.103 more log loss (paired 95% interval +0.063 to +0.140) and 0.036 more Brier error (+0.018 to +0.053).

An earlier [synthetic-temperature study](experiments/phase16/calibration_results.json) used the original 5,000 adapter and all 470 MMLU items for external assessment. Its temperature of 5.60 and the replay's temperature of 3.03 came from different calibration data and different weights. Their difference cannot be attributed to either factor alone.

### 3.4 Prompt repetition did not explain the gap by itself

A 96-item exploratory MMLU subset compared identical questions and weights with different prompts. V1 answered 59 correctly with one copy and 61 with two. Original 5,000 answered 55 and 58 respectively. The extra last-map instruction raised its count to 60. Repetition also raised raw log loss from 1.197 to 1.267 for v1 and from 1.691 to 1.864 for the adapter. These small differences do not isolate the effect of training with mixed option mappings. The earlier [three-seed study](experiments/gate4_phase2.md) used a different task and training budget.

## 4. Generator audit and interpretation

For the code and arithmetic families, the [generator](experiments/phase16/build.py) always included a distractor exactly five above the answer, with every other choice smaller. A solver can therefore select the largest option minus five without reading the problem. This rule matched all 12,000 affected examples in the pool and 1,250 of the first 5,000 examples. The audit demonstrates an available shortcut. It does not demonstrate that the model exploited it.

Several explanations remain plausible, including narrow template diversity, changing task tradeoffs, the loss function and the training–inference prompt mismatch. The experiment changed multiple factors relative to v1 and used one training lineage. Earlier seeds in other experiments cannot establish robustness for Phase 16. A smaller example count alone is insufficient evidence of better data efficiency.

If revisited, the first controlled test should preserve each problem and gold answer, randomize plausible distractors to break the shortcut, and compare matched training seeds. Include an options-only baseline, freeze the primary metric before training and use a new external panel. No further training is scheduled.

## 5. Record and disposition

The [reproduction guide](experiments/phase16/REPRODUCE.md) links the private checkpoint manifest and the code for both comparisons. The [first comparison](experiments/phase16/HEAD_TO_HEAD.md) includes Mac latency for v1 and 4,008. The latter used an unmerged adapter, so those timings are implementation-specific. The [combined results](experiments/phase16/replay_results.json) include the other candidates and paired estimates.

The Phase 16 prepaid balance decreased from $13.762509 to $8.029319, about $5.73 across the probe, original run and two replays. This is a balance-based estimate. Local evaluation used the existing Mac. The experiment is closed with [v1](https://huggingface.co/kpiya/kas-4b/tree/d0979b70aa06adca5553110f40745c040786b63e) as the sole official release.
