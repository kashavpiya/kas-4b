# Gate 4 · local Qwen3-4B transfer pilot

This experiment tests whether training on changed option letters transfers to new questions. It uses two independent rank-16 LoRA adapters initialized identically on the same pinned Qwen3-4B base. The base linear layers use MLX affine four-bit quantization with group size 64. Token embeddings stay at base precision. Both arms use 37 AdamW steps at 16 exposures per step. The corpus is synthetic. No external training or sealed evaluation is involved.

## Reproduce

From the repository root on Apple silicon, use the versions in the run manifest. Keep the original external files under work/external as described in experiments/GATE2_EXTERNAL_SOURCES.md. The Glaive data are used as evaluation proxies only.

```sh
.venv/bin/python -m experiments.gate4.download
.venv/bin/python -m experiments.gate2.transfer
.venv/bin/python -m experiments.gate2.glaive_candidates
.venv/bin/python -m experiments.gate2.retrieval_v2
.venv/bin/python -m experiments.gate4.design
.venv/bin/python -u -m experiments.gate4.run
.venv/bin/python -m experiments.gate4.report
```

Keep work/gate4/seed2512 to resume. For a clean replication use a separate workspace. Do not overwrite an existing experiment. The paired report resamples questions 10,000 times within each cohort. These intervals omit training seed variability.

## Load a saved adapter

Use a fresh base per adapter. Paths below assume the local directory layout. The archive contains both adapter folders under seed2512 and excludes the base weights. Obtain the pinned base via the download command above.

```python
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tuner.utils import load_adapters

model, tokenizer = load("work/gate4/base", lazy=True)
nn.quantize(model, group_size=64, bits=4,
            class_predicate=lambda path, layer: isinstance(layer, nn.Linear))
model = load_adapters(model, "work/gate4/seed2512/mixed_pq")
model.eval()
mx.eval(model.parameters())
```

Use build_eval_arms in experiments/gate3/core.py and score the final hidden state against only the allowed answer letters, as shown in experiments/gate4/run.py. Ordinary free-text generation is outside this test.

## Interpretation

The primary comparison is exact repetition on 200 distinct CommonsenseQA validation concepts after skipping the prior 200. Remapping rotates the first display while the second stays fixed. The preserved-letter control reorders the first display without changing which letter denotes each option. The raw single-read control also lacks the final-map note. Tool examples have two choices, a known source call, and no abstention. This cohort cannot measure whether a tool is necessary. The synthetic position and stress cohorts use the same generator family as training and should be reported separately from external tasks.
