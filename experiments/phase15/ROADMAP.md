# Kas-4B v2 training and release roadmap

The [selection screen](REPORT.md) did not qualify a replacement. The following are proposed future gates. No new training or release is scheduled.

## 1. Build an independent development panel

The next deliverables are a source and rights register, a split manifest, a paired power analysis and a frozen scoring protocol. Keep native v1 and four-bit v1 as anchors. Carry the mixed Qwen3.5 parent, targeted continuation and matched control. Do not select an individual seed from Phase 15 results.

- Source at least eight independently held-out domains. Include decision tasks, tool selection with a genuine no-call option, retrieval, quantitative reasoning, code and preference regressions. Keep distinct metrics for ordered ratings, free responses and multiple decisions per state.
- Separate training, calibration and development at the source-family or state level. Audit licenses, duplicates, templates, ambiguity and keys. Retain author and revision metadata. Exclude all earlier evaluation questions and the locked split from training.
- Size the panel before collecting outcomes. The fresh pilot's SD of seed-averaged paired differences was 0.3653. With independent items, a two-sided 5% test and 80% power, the rough planning formula (2.802 × SD / effect)² gives about 2,620 questions for a two-point gain or 10,480 for one point. These are illustrations. Simulate the planned domain and state clustering and allow for source heterogeneity. The 52 remaining screened CommonsenseQA concepts alone cannot resolve a small effect.

## 2. Run one controlled training comparison

Proceed only after the development panel and protocol are frozen. Use the local MLX stack and preserve all existing adapters. Benchmark one short run to budget time and memory first. No paid compute is assumed.

- Start each pair from the same mixed parent for seeds 2512–2514. Compare the current targeted recipe with a version replacing 40% of exposures with broad replay. Use independently authored tasks and retain ordinary positive instructions alongside exception handling. Balance correct labels, physical slots and option counts.
- Keep update count, optimizer, trainable modules, prompt mode and exposure budget fixed. Aim for 1,024 examples and 64 updates per arm for the first pilot. Record tokens, step time and peak memory. Match token budgets before making cost claims. Change one intervention at a time. Defer new loss functions and teacher labels.
- Score frozen parents and both children on the same panel. Report per-seed, per-domain and equal-domain paired effects, calibration, log loss, worst-domain change and leave-one-domain-out sensitivity. Advance only if the prespecified primary gain over v1 is at least one point with a 95% interval above zero, neither code nor preference drops over two points, pooled Brier worsens by at most 0.01 and mean latency stays within 1.25× v1. Freeze metrics and tolerances before running. If the pilot misses, diagnose the failing domain without tuning on locked data.

## 3. Scale conditionally

If independent development evidence passes, validate rights and availability for 25,000 unique training questions, then compare learning curves at 5k, 25k and 50k under explicit compute budgets. Stop when independent development quality per unit of compute stops improving. Consider 150k–300k only after separate review of costs and transfer. Keep the existing inline repeat engine as the reference. Treat explicit computation tools or multi-pass voting as separately costed product variants.

## 4. Qualify a release candidate

Test the intended production stack and a reproducible fallback on the same hardware. Verify tokenizer and option-label parity, fresh versus cached execution after divergent prefixes, long contexts, overflow behavior, special tokens and multi-question states. Disable unsafe cache reuse. Measure BF16, Q8 and Q4 using equivalent scorers, batch and length strata, throughput, p50/p95 and peak memory. Recheck the frozen regression and probability-quality gates.

Freeze a single candidate, the v1 rollback artifact, inference configuration, dependency versions, hashes and promotion criteria. Prepare a model card, rights record, reproducible tests and release notes including null results. Keep the locked evaluation sealed until explicitly authorized for final confirmation. Require a separate release decision before publishing any weights, submitting external scores or changing defaults.

## Decision today

Keep v1 available. The next work is independent panel design and power simulation. Do not start another layout sweep or a large training job on the basis of Phase 15.
