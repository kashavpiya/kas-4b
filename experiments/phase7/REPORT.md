# Phase 7 dataset readiness

**Ready for a controlled pilot.** No model was trained. The original development scores and answer keys remain unchanged.

## Review of 84 persistent misses

Manual content triage assigned one primary category to each question. The [review summary](review_summary.json) fingerprints the ordered input. Individual annotations stay in work/phase7/reviewed.jsonl.

| Category | Items |
|---|---:|
| Multiple plausible answers or unclear scope | 23 |
| Wording, spelling or encoding defect | 16 |
| Missing context or unspecified framework | 6 |
| Key warrants review | 5 |
| Arithmetic consistent with key | 8 |
| No obvious structural defect, key unverified | 26 |

These are review priorities, not a count of proven label errors. One binomial item gives both parameters and offers the computed standard deviation of 5.23, yet the key says information is insufficient. Two other questions refer to numbered statements that are absent. Specialist claims were not independently adjudicated. Because selection required failure on all 12 predictions, the counts cannot estimate overall dataset quality. Keep all reviewed items out of training.

## New synthetic data

The generator reads no benchmark content. Four families cover rule exceptions, inventory arithmetic, comparison of close fractions and near-matching identifiers. Each training scenario appears twice per arm with identical state and ordered options. Targeted pairs reverse or change the requested criterion. Control pairs ask for the same answer in two phrasings. The two arms are alternatives and must stay separate.

| Local file under work/phase7 | Scenarios | Rows | Qwen3.5 tokens | Maximum prompt |
|---|---:|---:|---:|---:|
| targeted.jsonl | 512 | 1,024 | 255,208 | 284 |
| control.jsonl | 512 | 1,024 | 248,296 | 276 |
| dev.jsonl | 128 | 256 | 63,240 | 278 |

Each arm balances gold positions within skill and pair member. A second solver recomputes answers from visible fields. Tests rotate displayed alternatives and reject corrupted labels. Both existing training prompt modes were tokenized locally. Targeted training uses 2.78% more tokens despite equal row counts.

The development split holds out scenarios and instruction wording while sharing task families. This measures transfer within a generator. Wording shortcuts remain possible. Exact stem checks against prior development rows and six-word checks against local public and development inputs cannot rule out paraphrases. The locked split was excluded from all checks.

## Reproduce and proceed

From the repository root, run the following with Phase 6 local outputs and the cached Qwen3.5 tokenizer.

```sh
.venv/bin/python -m experiments.phase7.review
.venv/bin/python -m experiments.phase7.validate
PYTHONPATH=work/decision-index-main .venv/bin/python -m pytest tests -q
```

Use the [manifest](manifest.json) to check regenerated rows. For the next pilot, freeze identical starting weights, paired seeds, prompt mode and update count. Compare both arms with the starting model. Score both members correct per development scenario as the primary outcome, report ordinary and changed criteria separately and test generalization with independent fresh tasks before scaling. Preserve original adapters.
