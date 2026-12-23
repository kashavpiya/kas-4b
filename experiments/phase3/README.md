# Phase 3 development protocol

Frozen before scoring. Evaluate the 12 existing Phase 2 adapters without fitting or tuning. Use 16 items in each of eight MMLU validation subjects for the primary development screen. Separately report 16 additional CommonsenseQA validation concepts from rows 401 onward. This small screen can reject obvious regressions. It cannot establish a general benchmark claim or rule out pretraining exposure. No locked data, paid jobs or redistribution of question text.

## Data

Download [MMLU validation](https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/validation-00000-of-00001.parquet) to work/phase3/dev.parquet. See [source audit](../GATE2_EXTERNAL_SOURCES.md) for CommonsenseQA. Run python -m experiments.phase3.prepare with DuckDB and the local development inputs. Retain the first 16 eligible IDs in lexical order per subject after removing shared normalized six-word stem sequences against the local public index data, MCQ pool, train/dev/cal, prior cohorts, Glaive candidates and earlier selected rows. This lexical filter misses paraphrases. Multiple subjects share the same source.

## Decision rule

Primary contrast is mixed minus exact training accuracy with exact repetition. Average the three seed differences within each question then average subjects equally. Bootstrap subjects and then items within each sampled subject with replacement 10,000 times (seed 2512). Advance a recipe for broader validation if its point gain is at least one percentage point and its paired 95% interval excludes zero in its favor. Otherwise defer scaling. Rank candidates descriptively by ordinary exact-repeat accuracy averaged over all seeds, breaking ties by remapped accuracy then lower median latency. Never select a single lucky seed.

Use Gate 4 mappings with seed 2512. Compare once_raw, exact_lastmap and rotated_lastmap. Report stale-label rate, agreement on the final answer between repeated formats, fraction correct on both, multiclass Brier score and batch-one warm latency (forward and answer softmax including synchronization, excluding tokenization). Rotate timing order. Raw single-copy wording differs from the repeated prompts. Secondary analyses are exploratory. No model promotion or locked evaluation follows automatically.
