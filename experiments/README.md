# Kas v2 first development run

This is a small diagnostic on public [When2Call](https://huggingface.co/datasets/nvidia/When2Call/tree/0582f7749df63a96fdc3070932e83e72396ace53) data, excluded from training. The 96 earlier tool-order pilot UUIDs in previous_pilot.txt also exclude their source siblings. Each new source contributes once. Short examples with at least two tools are selected using seed 2512. Keep tool order fixed. Randomize the final option map Q once, then compare Q, Q→Q and P→Q. P rotates the four candidate responses left one place. Decode from Q in all three arms. These pilots use the original v1 instruction without an explicit last-map reminder. The P→Q wording can confuse which letter applies. Retest with an explicit final-map instruction before drawing conclusions.

| Prompt | Correct | Total prompt tokens |
|---|---:|---:|
| Once | 25/48 | 27,339 |
| Exact repeat | 23/48 | 52,621 |
| Rotated first copy | 20/48 | 52,621 |

Relative to exact repetition, rotation repaired three answers and damaged six. The sample includes 24 cannot-answer, 13 clarification and 11 call targets. There are no direct-answer targets. These results are exploratory, use the same frozen checkpoint and are not a leaderboard submission.

## Reproduction on Apple silicon

Use Python 3.12 with mlx-lm, transformers and pytest. Stage the tokenizer files in work/kas-4b, work/Qwen3-4B and work/Qwen3.5-4B, the [frozen weights](https://huggingface.co/kpiya/kas-4b/tree/d0979b70aa06adca5553110f40745c040786b63e) in work/kas-4b and the original test/when2call_test_mcq.jsonl as work/mcq.jsonl. Place the [Decision Index checkout](https://github.com/apolinario/decision-index) in work/decision-index-main for the engine protocol. Run from the repository root.

```sh
PYTHONPATH=work/decision-index-main python -m pytest tests -q
python -m experiments.repeat --exclude experiments/previous_pilot.txt --out work/repeat-new.jsonl
python -m experiments.make_smoke
```

The last command generates work/Kas_v2_smoke.ipynb from the current serializer. Use a fresh T4 runtime for each base. The two-step synthetic fixture verifies gradients and adapter weight restoration. It does not test full optimizer resume or save a production checkpoint. No Drive mount or HF token is required.

The historical overflow sampler now runs with `python -m kas_engine.build_train_data --tokenizer work/Qwen3-4B`. It still requires the 0.2.1 rebuild. Do not feed those old pools into the v2 trainer without screening against current test content. To reproduce the original v1 code use commit 72157df. The checked-out Decision Index validator accepts choice and noul only.

Run `python -m experiments.tool_fixtures` to create 512 training and 256 development fixtures under work/fixtures. Each fictional record has four variants crossing operation availability with argument completeness. Tool families and record groups stay in one split. Both splits share a template, so this only checks pipeline mechanics. It is separate from the Colab two-step test and from all evaluation data.
