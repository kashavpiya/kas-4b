# Reproducing the Kas-4B closeout

The [technical report](../../TECHNICAL_REPORT.md) describes the experiment. The [research summary](../../research.md) records the release decision. Start in the repository root on the `v2/paired-validation` branch. None of the verification commands below submits a GPU job, changes a model or requires the locked evaluation.

## Public evidence

| File | Contents |
|---|---|
| [trajectory.json](trajectory.json) | Correct counts, mean confidence, raw log loss and eight domain counts at all 20 checkpoints and v1 |
| [prompt_results.json](prompt_results.json) | Five inference conditions on 96 MMLU items, using the original 5,000 adapter |
| [calibration_results.json](calibration_results.json) | Earlier synthetic calibration transfer study |
| [headtohead_results.json](headtohead_results.json) | Frozen sample hash, data revisions, temperatures, latency, v1 and 4,008 results |
| [replay_results.json](replay_results.json) | All four models on the external panel, plus replay fit details and paired intervals |
| [checkpoints.json](checkpoints.json) | Pinned private repository, revision, paths, sizes and SHA-256 hashes |
| [earlier_archives.json](earlier_archives.json) | Checksums and weight filenames for the two Gate 4 ZIPs and the Phase 8 ZIP, held separately |

The 18 earlier adapters are in existing local archives. Their checksums identify the originals and cannot reconstruct a missing ZIP. They are separate from the 20 Phase 16 checkpoints.

## Restore Phase 16 with authorized access

The pinned [private Hugging Face dataset](https://huggingface.co/datasets/kpiya/kas-v2-phase16-private/tree/acb7a64507ea1af6f4dda9a6344ab41960973e86) contains 104 files totaling 7,688,984,750 bytes. The public GitHub branch contains no checkpoint binaries. Access to the private dataset is required to download them. Use a local environment with Python 3.12, NumPy and huggingface_hub. Authenticate through the Hugging Face CLI if needed. Allow approximately 16 GB of free space for the Hub cache and independent copy.

```sh
python -m experiments.phase16.preserve
python -m experiments.phase16.closeout
```

The first command downloads missing objects into work/phase16/archive/private and checks each file against the Hub and committed manifest. The second command is offline. It verifies the SHA-256 digests, probability ranges, row counts, all v2 development results and the 446 disagreements between the two 5K adapters. Use normal Python with assertions enabled. If the original local baseline.jsonl or source.jsonl is absent, the script identifies the corresponding skipped checks. Both optional checks were run at closeout.

| Private path | Checkpoints | Origin |
|---|---|---|
| runs/ | 1,000 · 5,000 · 12,700 · 25,000 | Original run |
| curve/ | 5,512 · 6,008 · 6,504 · 7,000 · 7,512 · 8,008 · 8,504 · 9,000 | Restored runs/5000 |
| early/ | 1,512 · 2,008 · 2,504 · 3,000 · 3,512 · 4,008 · 4,504 · 5,000 | Restored runs/1000 |

Each directory holds adapter weights, configuration, model card, scores and resume.pt. The latter contains adapter and optimizer state, random number generator states, cursor and dataset revision. Restore for analysis by matching the exact branch and cursor. The [training code](train.py) uses Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`. The adapter files alone do not contain the base weights. We verified file integrity for every checkpoint. The two replays exercised checkpoint restoration, with no guarantee of bitwise agreement after further training.

## Recompute comparisons in the original workspace

The original local work tree also holds the row-level predictions, source panels, filters and model snapshots. These private inputs are excluded from Git. A fresh public clone alone cannot regenerate the inference comparisons. Use the [phase instructions](README.md) for data selection and inference. With the saved predictions present, the commands below regenerate or check the reported summaries.

```sh
.venv/bin/python -m experiments.phase16.prompt_study
.venv/bin/python -m experiments.phase16.compare
.venv/bin/python -m experiments.phase16.headtohead_report
.venv/bin/python -m experiments.phase16.replay_report
PYTHONPATH=work/decision-index-main .venv/bin/python -m pytest tests -q
```

The prompt study uses sample seed 1616 and the earlier 447-item MMLU subset. Its optional `--regenerate` flag recomputes the single-copy and last-map conditions locally. The external comparison uses seed 4008 and stratified paired bootstrap intervals with 10,000 draws. Check the aggregate JSON in work/phase16/curve/combined.json, work/phase16/headtohead/results.json and work/phase16/replay-calibration/comparison.json against the corresponding public result files above.

The original host used Python 3.12.16, MLX 0.33.0, mlx-lm 0.32.2, NumPy 2.5.5, DuckDB 2.0.1, Transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0 and huggingface_hub 2.8.0. The separate L4 training image used PyTorch 2.8.0 with CUDA 12.8, Transformers 4.55.4, PEFT 0.17.1 and Accelerate 1.10.1. See [launch.py](launch.py) for historical settings. Avoid running the launch, handoff or staging modules for verification.
