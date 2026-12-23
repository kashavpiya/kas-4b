# Phase 6 error audit

**Keep single reading as the baseline and leave confidence routing disabled.** The most useful training targets are distinctions between plausible alternatives and instructions that reverse the selection criterion. Test these hypotheses on newly authored examples before changing the recipe.

## What changed on rereading

The audit used 440 distinct development questions from Phases 4 and 5, six Qwen3.5 adapters and two matched formats (5,280 saved predictions). Phase 3 used different instructions and was excluded. Each repair or regression below counts one question-seed pair for mixed training. Majority counts require the same direction on at least two of three seeds and count each question once.

| Cohort | Questions | Repairs | Regressions | Majority repairs | Majority regressions |
|---|---:|---:|---:|---:|---:|
| MMLU | 312 | 51 | 38 | 19 | 12 |
| CommonsenseQA | 128 | 32 | 14 | 12 | 4 |
| MMLU with negative or exception cues | 39 | 5 | 14 | 2 | 5 |
| Remaining MMLU | 273 | 46 | 24 | 17 | 7 |

The last two rows partition MMLU. The cue screen used whole words “not”, “except”, “least”, “false” and “incorrect”. Mixed repairs versus regressions were 2 versus 5 in Phase 4 and 3 versus 9 in Phase 5. The exact-trained control also lost ground on these items (3 versus 12 overall). This post hoc screen can misclassify phrases such as “at least”. Subject mix and item difficulty may explain the pattern.

For mixed training, college biology had six repairs and no regressions. College medicine had five regressions and no repairs. Each direction appeared on only two majority-seed questions in its respective subject. With ten items per subject, these counts cannot support subject-specific routing.

## How correct answers were lost

On MMLU, 29 of 38 mixed regressions switched to a first-read runner-up, including ties. Confidence rose on 24 of the 38 regressions. Only one began at 80% confidence or higher. The Phase 5 margin rule flagged 21 of 38 regressions and 28 of 51 repairs across the pooled phases. Low margins identify both kinds of change. The pooled comparison includes the threshold development sample and is descriptive. Saved probabilities reveal ranking changes but cannot establish their internal cause.

On questions containing digits, mixed adapters repaired 20 responses and damaged 19. Numerical content alone offers little basis for triggering a reread.

## Persistent errors and next training data

All six adapters missed 57 of 312 MMLU items and 27 of 128 CommonsenseQA items on both readings. Across those 84 questions, 65 drew the same incorrect answer on all 12 predictions. Examples of concentrated misses include electrical engineering (4/10) and high school statistics (5/16). A persistent miss could also reflect ambiguity or a flawed key.

1. Review the local ID list in work/phase6/review.jsonl for ambiguity, missing context and key quality. Keep every development item out of training.
2. Author fresh paired tasks where a single exception or reversed criterion changes the answer. Balance answer positions and include neutral uses of cue words. Hold out whole templates.
3. Build independent examples with close distractors and verifiable answers, including units, denominators and conditional comparisons. Compare with a matched-size ordinary training control and check regressions on positive instructions.
4. Require fresh validation across domains before scaling. Do not select a new routing threshold on this audit.

Run python -m experiments.phase6.audit with the local Phase 4 and 5 files to regenerate the [aggregate counts](results.json). Missing counters represent zero. The local review list contains IDs only plus phase, subject and agreement flag. Raw questions and predictions remain local.
