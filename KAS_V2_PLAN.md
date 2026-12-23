# Kas 4B v2 master plan and paper protocol

Research proposal · December 2026 · v1 code at 72157df · No v2 training results yet

## Decision

Keep a locally deployable 4B-class model that returns probabilities over allowed answers. Start with the existing Qwen3-4B engine. Qualify Qwen3.5-4B as the challenger. Retain a causal, single-readout default so the resulting weights can still be tested in local runtimes. Treat the typed engine and GGUF chat as separate products with separate evaluations.

The paper asks **Does changing the order of the options on a second reading improve decisions on unfamiliar domains, at the same input budget as repeating the prompt verbatim?** The product may ship a different winner. Publish the result even if ordinary repetition wins.

## Compute plan · $0 in new out-of-pocket charges

Use the existing Google AI Pro membership and free quotas. After free capacity runs out, allow Hugging Face Jobs against existing credits only. No Windows PC, top-ups, automatic recharges or new charges. Track the actual GPU hours and units for reproducibility. Record credits consumed separately from new cash spending.

| Resource | Work | Limit |
|---|---|---|
| [Google Colab](https://colab.research.google.com/) | Primary CUDA compatibility tests, 4B adapter training and finalist runs | [Google AI Pro benefits](https://support.google.com/googleone/answer/14534406?hl=en) list 200 CCUs for eligible members. Verify the signed-in balance, assigned GPU and displayed burn rate. No fixed hours or renewal assumed. |
| [Kaggle notebooks](https://www.kaggle.com/docs/efficient-gpu-usage) | Independent evaluation shards and small ablations | Check remaining free GPU quota and kernel compatibility each session. |
| Existing M5 Pro Mac | CPU data preparation, fixture tests, MLX inference and statistical analysis | No hosted inference. Keep paired evaluations on the same runtime and precision. |
| [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing) | Fallback for unfinished training or final evaluation after free quotas run out | Verify [billing](https://huggingface.co/docs/hub/billing), available unexpired credits, automatic recharge off and no marketplace billing. Set a job timeout within the remaining balance after accounting for other usage and a safety margin. If uncertain, wait for free quota. |
| Existing storage | Compact adapter checkpoints, manifests and prediction logs | Use available local or included Drive storage. Keep unpublished material private. |

### First allocation

1. Complete Gate 0 fixtures locally. Save a deterministic split manifest. Measure frozen Kas on the development sample locally before spending units.
2. In Colab, start with the smaller of 10 CCUs or 5% of the available balance. At 200 available units, budget 10 for setup, 80 for matched pilots, 70 for finalist training and 40 for validation and recovery. These are ceilings. Check the [runtime limits](https://research.google.com/colaboratory/faq.html) and disconnect after each run.
3. Run 50 optimizer steps per candidate if the allowance permits. Start with text-only 4-bit QLoRA, rank 16, microbatch 1, gradient accumulation 16, gradient checkpointing and 1,024 tokens on examples that fit intact. Check longer repeated prompts separately. Use the same settings on both bases. The later rank-64 LoRA recipe is a reference if memory permits. Record any deviations.
4. Verify checkpoint restore before scaling. Persist adapter, optimizer, scheduler, random state, data cursor and revisions every 15 minutes and at session end. Estimate required units from measured tokens per second, total rendered tokens and CCUs per hour, allowing 20% overhead. Use a 2,000-question matched screening subset before the 25k pilot if needed.
5. Preserve a gold-label baseline and the controlled repetition experiment first. Defer 27B labeling, larger datasets and checkpoint averaging unless remaining free resources can cover them. Omit Modal from the default workflow because the free credit allowance alone does not prevent overages.

## Evidence and open questions

The [December 21 board](https://huggingface.co/datasets/multimodalart/decision-index-leaderboard/tree/c6b3e4abc7b1ef119bf9dffcf88d66f564d17f19) reports the following 0.4.1 scores. Full weights private same-skills at 60% and private new-domains at 40%. Public contributes zero directly. The [October release](https://huggingface.co/kpiya/kas-4b) scored 40.1 on 0.2.1. Compare models within an edition.

| Model | Full | Same skills | New domains | Public |
|---|---:|---:|---:|---:|
| Kas | 34.00 | 38.09 | 27.88 | 38.35 |
| ezjev s2 | 43.90 | 45.70 | 41.19 | 50.82 |
| Boole | 55.70 | 60.33 | 48.77 | 66.27 |
| Meteor v1.5 | 59.25 | 63.21 | 53.31 | 69.43 |
| LP | 60.49 | 64.50 | 54.46 | 71.25 |

Use ezjev as the first external milestone and Boole as a stretch comparison. A private score requires a board run. The local proxy cannot predict it reliably.

| Observation | What to test |
|---|---|
| [Builder](kas_engine/build_train_data.py#L67) enumerates labels while [engine](kas_engine/engine.py#L141) filters by tokenizer | Direct check of [Kas tokenizer](https://huggingface.co/kpiya/kas-4b/blob/d0979b70aa06adca5553110f40745c040786b63e/tokenizer.json) with special tokens off. First mismatch is position 69, BQ versus BR. Of the first 77, 128, 151 and 255 candidate strings, respectively 1, 6, 8 and 18 split. Both Qwen bases also first diverge at 69. Verify contextual tokenization at the actual assistant boundary. |
| POP909 0.40, BANKING77 59.40 | A shift in labels does not automatically shift answers because each prompt supplies its own mapping. Count affected training targets, inspect truncation and compare corrected training. No causal attribution yet. |
| [Binary lookup](kas_engine/build_train_data.py#L131) skips Python booleans and both paths discard criteria | [RAGTruth adapter](https://github.com/apolinario/decision-index/blob/main/decision_index/suite/build/adapters_added.py#L118) demonstrates the incompatible type. Audit the actual v1 source rows if recovered. For ACOS 10.46 per-review F1, inspect prevalence, precision, recall and predicted positive counts. |
| Home appliance 10.23 exact match across 88 cases, When2Call 45.40, GSM8K 25.82 | Measure field accuracy alongside all-fields-correct. Separate call/clarify/abstain errors. Check arithmetic with independent problem generators and plausible distractors. |
| CRUXEval 87.89, Habermas 69.99 | Preserve related skills with independently sourced replay and regression tests. Check source overlap before interpreting strong results as transfer. |
| [Data plan](DATA.md) assigns 4,500 of 12,700 examples to RouterBench, SGD and ForecastBench | [Scoring kit](https://github.com/apolinario/decision-index) lists the first two as display-only and ForecastBench as retired. Keep examples only where dev transfer warrants them. |
| Public table shows one unanswered ToolRet request. Another report cites 91.5% coverage elsewhere | Obtain the exact run, denominator and failure codes. Private misses, timeouts, unsupported ordinal requests and context overflow are competing explanations. Do not infer their shares. |

## Gate 0 · Reconstruct a trustworthy baseline

1. Freeze checkpoint, tokenizer, suite, model template, prompts, seeds and environment by revision. Recover or reconstruct the missing trainer and record differences. Preserve the unmodified released engine as V1. Save per-request predictions and reasons for failures. Keep source IDs, never private evaluation content.
2. Add one shared serializer and label table. Test 2/4/10/68/69/77/128/151/255 options, Unicode, empty state, null descriptions, Boolean and string targets, invalid targets and arbitrary keys. Assert unique one-token codes, round-trip answer mapping and exact train/inference prefix parity with thinking off. Check the supervised answer survives packing. Derive option counts from the schema. Log source rows, flattened questions, skips and label histograms.
3. Preserve binary criteria and polarity. Implement ordinal score only against the pinned interface and reference fixtures. Preserve level order and validate the required output distribution. Never shuffle ordered answers, references like “both A and B”, or choices with position-dependent meaning.
4. Tokenize the complete rendered prompt. If two copies exceed the limit, try one. If one exceeds it, report unsupported. Track fallback separately. Fit global versus per-type temperature on a separate calibration split using negative log likelihood. T=1 in [NOTES.md](NOTES.md) is an identity transform. Temperature cannot fix choice argmax errors. Recover held-out logits or budget a new pass.
5. Compare V1, corrected inference on frozen V1, and a corrected Qwen3 retrain separately. Passing the new tests alone does not establish a score gain. Require zero silent drops and correct mapping on all fixtures before scaling.

## Gate 1 · Establish the paper baseline first

Use frozen Kas before generating teacher labels. Build a small disjoint development sample for timing, variance estimates and debugging. Retain a sealed set of source families for the final paper. No fitting on public test answers. Keep the v1 public scores descriptive because they have already influenced this plan.

For a choice item, sample an initial order P and a second order Q that moves every option, independent of the gold answer. Use a fixed seed per item. Apply the same underlying pair across conditions. Render fresh positional codes in each view. Preserve stable semantic IDs internally.

| Arm | Input and readout | Purpose |
|---|---|---|
| A | One copy Q | Single-read reference |
| B | Q followed by Q | Scion-style exact repeat |
| C | P followed by Q | Proposed reordered repeat |
| D | P and Q in independent forwards, average probabilities after undoing each permutation | Compare with permutation ensembling |
| E | Q with one copy of evidence and a repeated question/options block | Cheaper partial repetition |

B and C have identical final views, separators and final instructions. Both use **one forward pass and one final prediction**. State explicitly that the last option map controls the answer. Compare actual token counts, report any differences and run a matched-length sensitivity check. Use the same common-fit items for efficacy and all requests for deployment coverage. D has two readouts. Do not describe it as compute-equivalent without measuring it.

Example with stable meanings

| View | A | B | C | Correct label |
|---|---|---|---|---|
| P | red | blue | green | B |
| Q | green | red | blue | C |

For the question “Which color is the sky on a clear day?”, C must output C. Map back to blue before comparing probabilities. Track how often the model copies the first label B. Include a control that reorders display lines but keeps each letter attached to its meaning, separating position changes from letter reassignment.

## Gate 2 · Data and pilot

Proposed pilot of 25,000 **unique questions before augmentation**. Keep multi-question states together. Allocate half to broad cross-domain decisions and half to the following skill mix expressed across varied domains. These are starting quotas across the full pilot.

| Skill | Count | Candidate source and checks |
|---|---:|---|
| Intent, entailment and evidence verification | 5,000 | Author synthetic policies with explicit exceptions and deterministic entailment labels. Add licensed human examples after audit. |
| Tool selection and clarification | 4,000 | [Glaive v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) lists Apache-2.0. Review provenance, validate calls, remove invalid or ambiguous cases and hold out tool families. |
| Multi-question state and ordered rubrics | 4,000 | Generate inventory, scheduling and workflow states with executable transition rules. Hold out entire generators. |
| Retrieval and large candidate sets | 3,500 | Build tagged catalogs and distractors from owned data. Split by query and catalog. Include 2–255 eligible options and balance correct positions. |
| Arithmetic and symbolic reasoning | 3,000 | [DeepMind mathematics dataset generator](https://github.com/google-deepmind/mathematics_dataset) uses Apache-2.0 code. Verify generated-data terms and exclude overlapping problem families. |
| Rare positives and sentiment | 2,500 | Controlled aspect mentions, absent aspects, negation and hard negatives. Retain natural prevalence in evaluation. |
| Code execution and preferences | 3,000 | Execute independently authored bounded toy programs in isolation. Use consented preference labels or independently licensed examples. Keep objective and subjective metrics separate. |

This is a sourcing plan, not a cleared dataset. Require source, revision, upstream rights, split, generator, teacher, label origin and deduplication records. Exclude unresolved sources from redistribution. Never assume a model license clears its corpus. Include independent human-authored test sources to expose synthetic shortcuts. Screen exact and near duplicates across all public editions, source groups and internal splits, including paraphrases and shared templates. Split before generation or flattening. Reserve separate development, calibration and locked evaluation families.

## Gate 3 · Model and loss experiments

- Smoke-test Qwen3.5 on a short job before any full run. Record exact CUDA, PyTorch, Transformers, FLA and convolution versions. Treat FLA 0.5.2 as a candidate pending compatibility tests. Compare fresh forwards against cached ones after divergent prefixes, repeated calls and long contexts. Start uncached. Recurrent state cannot be assumed rewindable with a KV crop. Disable reuse if parity fails.
- Compare Qwen3 and Qwen3.5 with identical source groups and training recipe. Start from v1 LoRA rank 64, alpha 128, effective batch 16, learning rate 1e-4 and a one-epoch pilot. Log effective tokens, optimizer steps, modules, memory, throughput and truncation. Match examples first and run a token-matched control for training-cost claims. Select on development performance and latency.
- For the paper, cross two training regimes (ordinary versus shuffled choice order) with A/B/C at inference on each checkpoint. Sample a new order per eligible exposure and remap the gold label. Keep the number of exposures constant. Use the same final checkpoint for each paired inference comparison. Add explicit paired consistency loss only as a follow-up. Align distributions by semantic ID before comparing them.
- For the product, start with cross-entropy over valid options. Separately test adding Brier loss, then compare pure gold with 50% gold and 50% teacher probabilities. Add a frozen stage-one KL penalty only after establishing the distillation effect. Select coefficients on dev. Avoid combining all changes in one comparison.
- Scale the winning recipe to 50k, then 150k–300k only if independent development domains improve per dollar. For stage two, compare targeted refinement with and without 40% replay under a fixed budget. Gate on code and preference regressions. Try averaging compatible weight deltas from the same base last. Do not average LoRA factors independently.

### Teacher shortlist

Model cards and [board data](https://huggingface.co/datasets/multimodalart/decision-index-leaderboard) checked in December 2026. Latencies are board medians for individual engines, not offline labeling throughput.

| Teacher | Card license | Full | Median ms | Reason to test |
|---|---|---:|---:|---|
| [Perplexity Decider v1.3 27B](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) | Apache-2.0 | 67.67 | 139.4 | First choice for quality. Packed fast path and [Boole precedent](https://huggingface.co/wshobson/Boole-4B). |
| [Cloudflare Clef](https://huggingface.co/Cloudflare/clef) | Apache-2.0 | 54.92 | 102.1 | Joint schema readout for multi-question states. |
| [Vega 27B](https://huggingface.co/vllm-sr/Decision-2.0-Vega-27B) | Apache-2.0 | 58.01 | 119.6 | Joint choice, binary and ordinal support. |
| [Torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b) | CC-BY-NC-4.0 | — | — | Exclude from the permissive track along with [Meteor](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-4B) and [LP](https://huggingface.co/listeningpost/LP-Decision-4B). |

Run the same 1,000 training questions, stratified by length, type and questions per state. Measure warm and end-to-end questions/s, valid distributions, peak memory, gold log loss and calibration. Check probabilities against reference inference before caching. Select on quality and **cost per 1,000 valid labels** = hourly rate × elapsed seconds / 3,600 × 1,000 / valid labels. For this optional test use equivalent list prices only for reporting. Reserve existing Hugging Face credits for core training and evaluation first.

## Gate 4 · Shipping

Compare the best single-copy, exact-repeat and reordered variants on the same hardware. Then try a calibrated margin gate that requests a second read only when necessary. This requires an intermediate prediction. Include its cost and compare against random routing at the same second-read rate. Optimize the threshold on dev and freeze it. Report latency by length and batch size, p50/p95, throughput, peak memory, coverage and calibration. Recheck BF16 versus Q8 and Q4 with an equivalent label scorer. Never transfer engine scores to free-form chat.

Promote a model only after checking paired uncertainty, per-domain failures, source rights, fresh-versus-cached parity and regression tolerances set before evaluation. Submit the frozen engine once for external confirmation. Publish losses and null results alongside wins.

## Paper protocol

**Working title**  
*Does a Second Reading Help? Option Order and Prompt Repetition in Small Decision Models*

**Contribution to test**  
An equal-final-view comparison of identical and reordered rereading, plus a measurement of whether training-time permutation changes the effect on unseen domains. A second contribution could be a reproducible evaluation harness for answer stability, coverage and compute. Avoid a priority claim until a further literature review establishes novelty.

### Related work to cite and distinguish

- [Sinan Ozdemir, Scion](https://github.com/sinanuozdemir/ai-experiments/tree/main/experiments/scion) inspired Kas. Its reported 4B gain of 1.3 points belongs to Scion. The v1 repo contains no Kas repeat ablation.
- [Prompt Repetition Improves Non-Reasoning LLMs](https://arxiv.org/abs/2512.14982) motivates the exact-repeat control. A repeated input lets later tokens attend to the earlier copy while keeping output length fixed.
- [Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882) and [option-order sensitivity](https://arxiv.org/abs/2308.11483) motivate positional and label-bias controls.
- [Permutation self-consistency for ranking](https://arxiv.org/abs/2310.07712) and [Guided Permutation Scoring](https://aclanthology.org/2026.findings-emnlp.1290/) motivate the independent-forward baseline. [Permutation-aware GRPO](https://arxiv.org/abs/2603.21016) is relevant training-time prior work. Compare objectives, access to labels, passes and task types explicitly.

### Preregister before opening the final set

1. **Primary contrast.** C minus B in percentage points of macro-average domain accuracy on eligible, single-correct, unordered choice items. Predeclare the corrected baseline checkpoint, fixed seed list, eligible domains, tie rule and fallbacks before evaluation. Use frozen Kas for exploratory work and a prespecified corrected model on untouched sources for confirmation. Replicate on a second backbone. Do not pick the checkpoint with the largest observed test effect.
2. **Sampling.** Target at least eight independent held-out domains with multiple sources where possible. Use pilot disagreement rates, source clustering and a prespecified minimum useful effect (proposed +1 point) to simulate power before choosing sample size. If underpowered, report exploratory intervals. No repeated peeking. Average four seeded order pairs per item where feasible, enumerating distinct orders for small sets. Keep siblings from the same state together. Do not count permutations as independent samples.
3. **Inference.** Average within item, then domain, then across domains equally. Use a paired hierarchical bootstrap over domains and state groups with 10,000 resamples and 95% intervals. Publish per-domain effects and leave-one-domain-out sensitivity because domain counts are small. Use three training seeds for final training claims and show each separately. Treat secondary comparisons as exploratory or apply Holm correction to a predefined family.
4. **Secondary outcomes.** Report semantic answer flip rate across orders, consistent accuracy (correct for every tested order), log loss, multiclass Brier score, calibration curves, first-letter copying, coverage and latency. Stable wrong predictions are still wrong. Report paired effects by option count, context length, source and model. Keep F1, nDCG and multi-field exact match separate from the primary accuracy endpoint.
5. **Decision rule.** Call C superior only if the primary interval excludes zero in its favor. Discuss practical relevance against the prespecified effect and measured cost. A smaller flip rate alone supports a stability claim. If the interval spans meaningful harm and benefit, the experiment is inconclusive. If C loses, analyze letter conflicts and whether augmentation removes the need for a second read.

### Manuscript and release package

| Section | What to write or show |
|---|---|
| Abstract | Motivation, paired intervention, number of models/domains, primary effect with interval and measured cost. Fill numbers only after the lock is opened. |
| Introduction | Explain why repeated reading may give a causal model more context and why changed letters might interfere. State both competing predictions. |
| Methods | Diagram P→Q versus Q→Q, label restoration, sampling rules, training objectives and common-fit policy. |
| Evaluation | Publish source splits, uncertainty method, excluded cases, exposure controls and hardware. |
| Results | Table 1 for A–E, Table 2 for shuffle training × inference, Figure 1 for per-domain paired effects, Figure 2 for accuracy versus p95 latency. Separate the engineering leaderboard from the causal experiment. |
| Error analysis | Show anonymized examples where both copies agree, a changed order fixes a mistake, or the first code wins incorrectly. Include short and long prompts. |
| Limitations | Prior exposure to public benchmarks, private suite opacity, uncertain pretraining overlap, synthetic artifacts, limited backbone diversity, ordered choices and language coverage. |
| Reproducibility | Release prompt templates, hashes, eligible task manifest, random seeds, environment lock, exact commands, aggregation scripts and allowed predictions. Provide reconstruction recipes for restricted data. |

**Minimum publishable study.** Finish Gates 0 and 1, confirm on a second checkpoint, and run the controlled training-order comparison if resources permit. A clean inference study can stand alone if the paper narrows its claims. Distillation, large-scale training, routing and a leaderboard submission are optional for that paper. Start with a dated protocol, then a reproducible preprint. Consider an NLP findings or efficiency workshop submission based on the breadth and strength of the results.

## Phase 16 · 50K continuous training plan

Prepare and validate all 50,000 examples on the Mac before using GPU time. Use one shuffled, continuous training run with progress checks at 1,000, 5,000, 12,700, 25,000, 35,000 and 50,000 examples. Save model and optimizer state at each checkpoint so the run can resume or stop based on development results.

Run a 15-minute Hugging Face NVIDIA L4 compatibility test, then proceed to the continuous run if it passes. The L4 rate checked on 2026-12-23 was $0.80/hour. Keep total Hugging Face charges at or below $50, with a $5 reserve. Current prepaid credit was $13.76 at the last check. Do not buy more credits without separate authorization.

At each checkpoint, evaluate on the independent development set and compare with the v1 baseline. Keep the final evaluation sealed. Verify adapters and checkpoint reloads, then produce the final statistical report. Update PROGRESS.md and commit each completed task to GitHub.

Current state: HF authentication works, no active Jobs were found at the last check, and no Phase 16 GPU job has been launched. Dataset and trainer preparation remain to be done. A ChatGPT usage reset is expected in about an hour from the user's latest report, so resume then if the user prefers.
