# Phase 14 independent layout protocol

Frozen before inference. Compare inline with one option per line under conventional A–D order. Use 128 public MMLU validation questions from 16 subjects absent from Phases 3–5, eight per subject in lexical ID order after the existing eligibility and six-word screening. The source is shared with earlier work and pretraining overlap is unknown. Keep original option order, Unicode and answer keys. No locked data.

Primary endpoint is lines minus inline accuracy on the three targeted Phase 8 Qwen3.5 adapters using the Phase 13 single-read instruction. Secondary check uses Kas Engine's default repeated serialization and instruction on the same adapters. The actual shipped Qwen3 model and runtime are outside this test. Do not compare reading modes as if they differed only in repetition.

Require a positive lower 95% endpoint for primary accuracy, no first-position loss, no later-position loss, no decline in repeated-format overall accuracy, and mean time increases of at most 10% in each mode before recommending integration testing. No automatic default change. Report other conditions descriptively.

Pair layouts within each question and seed. Average seed differences per question, then bootstrap subjects followed by questions within each selected subject, 10,000 draws with seed 2512. Keep seeds paired. Report first versus later positions as descriptive item-weighted changes because correct letters follow the source. No causal attribution of letter or slot effects. Time warmed synchronous batch-one MLX forward and answer softmax, excluding tokenization, with fixed shuffled prompt order.

Run the design, score and report modules under experiments.phase14 with existing local development data and adapters. Only aggregate results and hashed source IDs are tracked.
