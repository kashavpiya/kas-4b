# Phase 8 controlled continuation pilot

Frozen before training. Start each paired run from the verified Phase 2 mixed Qwen3.5 adapter for that seed (2512, 2513, 2514). Keep those files read-only. Compare starting, targeted and control adapters. Use identical row permutation and mixed_pq training rotations within each seed, fresh AdamW state per child, Gate 4 schedule and rank-16 q/v targets, one epoch of 1,024 exposures in 64 updates of 16. Equal exposures do not imply equal token counts. Use every final checkpoint without selecting seeds.

Primary outcome is both members correct per Phase 7 development scenario under once_lastmap. Report targeted minus control and targeted minus starting in percentage points. Average paired differences across seeds within each scenario and bootstrap scenarios within each of four equally weighted skills, 10,000 draws with seed 2512. Show first and changed instructions separately. These intervals condition on the fitted seeds and generator families.

Regression checks use all 312 MMLU and 128 CommonsenseQA questions from Phases 4 and 5, separately. Reproduce starting predictions and compare single-read accuracy. These are reused development items. Advance only to independent validation if both primary intervals are above zero and mean targeted accuracy loses at most two points against starting on each external cohort and on ordinary synthetic instructions. Otherwise defer scaling. No automatic promotion, locked evaluation, cloud runs or new purchases.

Run the preflight, run and report modules under experiments.phase8 from the repository root using the original local inputs and environment. The serial runner uses a separate exclusive lock and resumes optimizer checkpoints. Never start a duplicate.
