# Phase 5 selective rereading

Frozen before inference. Use the Phase 4 first-read top-two probability gap's 20th percentile on the 192 MMLU validation questions pooled across three mixed Qwen3.5 seeds. No outcomes enter threshold selection. Route when the gap is at most the manifest cutoff. Apply the same threshold to all seeds and the exact-trained control.

Evaluate 10 fresh items per subject from 12 MMLU validation subjects absent from Phases 3 and 4, plus 64 additional CommonsenseQA items separately. Reuse the lexical screen and exclude all prior Phase 3 and 4 items. This is a small public development sample with unknown pretraining overlap.

Compare matched single, direct repeated prompt, selective and random routing. Replay both measured outputs offline. Selective and random policies pay for the first pass plus the full repeated prompt when routed. Direct repetition only pays for the repeated prompt. Report mean latency for cost comparison, including warm synchronized batch-one model execution and excluding tokenization and routing overhead. Use the analytical expectation for uniform random subsets of the same size within each seed and dataset.

Primary contrast is selective minus expected random accuracy for mixed training. Resample subjects and then questions within drawn subjects 10,000 times with seed 2512, keeping all seeds paired and recomputing route rates. Recommend further testing only if the primary 95% interval is above zero, selective accuracy exceeds single, and selective mean latency beats direct repetition. No deployment or scaling. Other comparisons are descriptive.

With prior local inputs available, run the prepare, score and report modules in experiments.phase5 in sequence. Keep raw rows, outputs and adapters local.
