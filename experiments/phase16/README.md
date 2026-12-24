# Phase 16 · Closed

V1 remains the official release. See the [final report](../../TECHNICAL_REPORT.md) and [offline reproduction guide](REPRODUCE.md). The launch and handoff descriptions below record past experiments. No worker or restart is required.

## Preparation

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

## Calibration and dense replay

Run the calibrate module, then calibrate --extra, then compare using the project interpreter. Both temperatures minimize log loss on the original 2,688 synthetic development items. MLX scores native v1 and the rank-64 Qwen3 adapter on the same repeated four-option prompts. Development comparisons use 23 fresh MMLU validation items from unused subjects and 447 additional items from previously sampled subjects. Earlier panels were screened by ID and six-word overlaps. Pretraining exposure is unknown. The locked evaluation remains sealed.

Fitted T=5.599 reduced 5K log loss from 1.571 to 0.957 on 470 items, but mean confidence fell from 91.81% to 51.35% at 66.38% accuracy. V1 got 316 correct versus 312 for 5K. Secondary leave-one-subject-out fits on the public validation items suggested 3.03–3.37 for 5K and 1.81–2.15 for v1. This is exploratory and does not change defaults. See calibration_results.json.

The separate replay restores runs/5000 with optimizer state from private revision 7fba240b191652df9a804beb5e320e7d9735cc0f. It saves under curve/ at the first original update boundary reaching each requested checkpoint. Preserve the short update at 12,700 for comparison. End at 15,004 or the time guard. No exact numerical replay guarantee. The watch module records private uploads and development metrics in work/phase16/curve/curve.csv. It applies the fixed 5K temperature to later adapters as a diagnostic only. The replay uses a 180-minute timeout, no retries and a $2.42 reservation.

## Revised replay boundary

Stop the existing replay after the private 10,008 upload. The local handoff module checks remote files every ten seconds and waits for confirmed cancellation before requesting one 120-minute L4 replay from the original 1,000 checkpoint. Keep the Mac online for the switch. The remote 5K–15K job itself has no new stop rule. The early replay uses the original 16-example updates through 5,000, evaluating after each 500-example target under early/. The dashboard marks its 5,000 score with an asterisk to distinguish it from the original. No second submission if early_id is present, including pending.

The immediate switch superseded the 10K guard. The last verified checkpoint was 9,000, and the original 1K–5K replay was submitted after cancellation. The launcher also accepts low L4 availability at the same verified rate. Do not restart the handoff.

## Four-condition local comparison

The 4,008 checkpoint was selected on synthetic development accuracy. Calibrate both models on the same 400 MMLU validation items and keep that temperature fixed on the new panel. Use the existing virtual environment on the Mac, with the phase work directories and private checkpoint access.

```sh
.venv/bin/python -m experiments.phase16.calibrate_4008
.venv/bin/python -m experiments.phase16.headtohead
.venv/bin/python -c 'from experiments.phase16.headtohead import evaluate; evaluate("v1")'
.venv/bin/python -c 'from experiments.phase16.headtohead import evaluate; evaluate("4008")'
.venv/bin/python -m experiments.phase16.headtohead_report
```

The first step uses the earlier MMLU panels and requires the existing curve directories. The inference steps run in separate processes. The report verifies prompt-token hashes and answer invariance before calculating paired differences. Source questions and individual predictions stay local under work/phase16/headtohead.

## Replay calibration at 3,512 and 5,000*

The asterisk denotes the adapter from early/5000. It differs from runs/5000. The two new candidates use the same 400-item fit split, 70 held-out MMLU items and separate 1,000-item comparison as 4,008. The temperature minimizes mean log loss on the fit split only. The comparison panel has already been inspected in previous experiments. Treat these results as exploratory development evidence.

With the earlier panels, reference predictions and private weights available, run from the repository root.

```sh
for cursor in 3512 5000; do
  .venv/bin/python -m experiments.phase16.replay_calibration "$cursor" || break
  .venv/bin/python -c "from experiments.phase16.headtohead import evaluate; from experiments.phase16.replay_calibration import adapter_for; evaluate('early-$cursor', replay_adapter=adapter_for('$cursor'))" || break
done
.venv/bin/python -m experiments.phase16.replay_report
```

Local temperatures and the comparison are under work/phase16/replay-calibration. Confidence and calibration metrics use only the four allowed labels. All paired intervals use the same within-source resampling as the initial comparison. No change to engine defaults.

[Results](replay_results.json) on the 1,000-item panel favored 5,000* among v2 candidates by observed accuracy (83.2%) and scaled log loss (0.532). Its accuracy difference from 4,008 was +0.5 percentage points with a paired 95% interval of −0.5 to +1.5. Both new temperatures improved log loss and Brier score but left mean confidence below accuracy. For 5,000*, ten-bin calibration error rose slightly from 10.67% to 11.13%. Retain native v1 (85.2%, log loss 0.429).
