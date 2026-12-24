# Phase 16 preparation

Run from the repository root with the existing virtual environment and pinned Gate 4 Qwen3-4B tokenizer. Keep local material under work/phase16.

- Run `python -m experiments.phase16.build` to generate 50,000 synthetic examples with doubled Gate 2 quotas and mixed repeated views. The training file stores token IDs, zero-based target and option count. The manifest records the token alphabet and SHA-256 digests. The longest prompt has 5,097 tokens. No truncation.
- This candidate uses binary approvals to avoid conflicting denial reasons, exact aspect extraction instead of binary sentiment, bounded modular loops and packing arithmetic. No teacher or external training corpus. Exact prompt checks cover Gate 2 train, dev and calibration. Template diversity, near duplicates and cross-edition overlap need further review before production use.
- Run `python -m experiments.phase16.panel` to score frozen native v1 locally. The panel has 336 blocks of eight procedural questions, sharing random draws within each block. Compare mean accuracy with the same repeated prompts, bootstrap by block and report per-family changes. This diagnostic does not establish human-task transfer or release eligibility.
- Run `python -m experiments.phase16.probe` for a local dry run. The separate dispatch function reserves a maximum of 22 cents before submission. The compatibility job tests the longest prompt, two optimizer updates and checkpoint reload. Discard probe weights. Reconcile billing and throughput before any continuation. Leave automatic recharge unchanged and preserve at least $6 in prepaid credits.

## Continuous run

The compatibility probe passed at 852 input tokens/s over 32 timed examples with peak allocation of 10.61 GB. The observed credit decrease was $0.04. Native v1 scored 1,365/2,688 on the synthetic panel.

The stage module uploads only train.jsonl, dev.jsonl and manifest.json. The launch module checks the private dataset revision, reconciles the probe, reserves $7.55 and submits one L4 worker with a 565-minute provider timeout. This is a one-time launcher. Do not run it again for an existing job.

The worker starts fresh from the pinned Qwen3-4B base, applies rank-64 LoRA to Q and V and accumulates up to 16 examples per update. It sorts only inside each update for right padding. It shortens the last update before each milestone as necessary. Scores use the last real token and only valid answer logits.

At each milestone the worker saves adapter and optimizer state, reloads locally and checks logits, evaluates the panel and uploads the directory to the private repository under runs/<cursor>. The time guard attempts an additional save after 550 training minutes. A provider interruption can lose work since the previous upload. For a reviewed continuation, specify RESUME as the saved cursor, RESUME_REV as the private checkpoint commit and keep REV fixed to the original data commit. Reconcile remaining credit before dispatch.
