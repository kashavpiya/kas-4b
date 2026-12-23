# Gate 2 External Dataset License Audit (2026-12-23)

Status: Sourcing specification only — no external datasets have been downloaded into `work/gate2/` or trained on yet. Keep `nvidia/When2Call` evaluation splits strictly excluded from training.

| Dataset | Verified License | Track | Intended Role | Notes / Checks Needed |
|---|---|---|---|---|
| `glaiveai/glaive-function-calling-v2` | **Apache-2.0** | Permissive **train** | Tool selection & clarification | Audit synthetic provenance, validate JSON tool calls, remove ambiguous/invalid rows, split strictly by tool family. |
| `open-thoughts/OpenThoughts-114k` / `OpenThoughts3-1.2M` | **Apache-2.0** | Permissive **train** | Reasoning / math / code candidate pool | Verify underlying source provenance per subset before inclusion; deduplicate against public Decision Index tasks. |
| `google-deepmind/mathematics_dataset` | **Apache-2.0** (code) | Permissive **train** | Arithmetic & symbolic reasoning | Verify generated-data terms; hold out entire problem families for dev/eval. |
| `cais/mmlu` | **MIT** | Permissive **eval** (check contamination) | Multi-domain human-authored MCQ | Useful independent human-authored transfer check (check pretraining overlap). |
| `nvidia/When2Call` | **CC-BY-4.0** (dataset card; repo Apache-2.0) | **Eval only** (attribution required) | Human/real tool-choice evaluation | Already used in 48-case Gate 1 diagnostic (plus separate 96-case pilot). **Do not train on held-out eval.** |
| `allenai/sciq` | **CC-BY-NC-3.0** | **EXCLUDED** | None | Non-commercial restriction — excluded from permissive track. |

## Required Before Any External Training Run
1. Pin exact HF dataset revision / commit hash for every included dataset.
2. Run exact and 6-gram deduplication across all splits AND `work/mcq.jsonl`, `experiments/previous_pilot.txt`, and public Decision Index editions.
3. Preserve group/source/tool-family boundaries across `train` / `dev` / `cal` / `locked_eval`.
4. Never substitute synthetic generator metrics for independent human-authored evaluation.

## Local audit update · 2026-12-23 UTC

- [CommonsenseQA](https://aclanthology.org/N19-1421/) is external development data only. The [card](https://huggingface.co/datasets/tau/commonsense_qa) lists MIT. Download [pinned validation parquet](https://huggingface.co/datasets/tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/validation-00000-of-00001.parquet) as work/external/csqa.parquet. Run `.venv/bin/python -m experiments.gate2.transfer` with DuckDB installed. Filter duplicate choices, sort by hashed ID and retain one eligible item per concept. Of 1,221 items, 1,197 have distinct choices and 771 remain after grouping and eligibility. First 200 used for exploratory rotation tests. Pretraining overlap unknown.
- [Glaive pinned file](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/resolve/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac/glaive-function-calling-v2.json) saved as work/external/glaive.json. Run `.venv/bin/python -m experiments.gate2.glaive_candidates` for [audit counts](glaive_audit.json). Only two-tool immediate calls, distinct names and descriptions, required and allowed argument keys, primitive type and enum checks. Keep first accepted occurrence per normalized query. No tool execution. Descriptions may still overlap semantically. Excludes abstentions and clarification turns, so cannot measure when to call. Review provenance, conflicting duplicates, near duplicates, benchmark overlap and split by tool families before use. No external training authorized by this audit.
