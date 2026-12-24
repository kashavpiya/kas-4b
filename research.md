# Kas-4B v2 research closeout

**24 December 2026 · Experiments complete · Official release remains [Kas-4B v1](https://huggingface.co/kpiya/kas-4b/tree/d0979b70aa06adca5553110f40745c040786b63e)**

We asked whether a smaller set of synthetic decisions could improve the accuracy and confidence estimates of a 4B-parameter model. **The strongest synthetic result did not transfer to the external comparison.** At 4,008 examples, v2 answered 36 more synthetic questions correctly than v1. On 1,000 external questions it answered 25 fewer correctly. The best observed external v2 result came from the replayed 5,000 checkpoint, which still trailed v1 by 20 answers.

The [technical report](TECHNICAL_REPORT.md) documents the methods, negative findings, uncertainty and limitations. The [reproduction guide](experiments/phase16/REPRODUCE.md) covers the frozen data, checkpoint inventory and verification commands.

## Release decision

Keep the original v1 weights and temperature of 1.0. No v2 adapter was promoted, merged into the release or submitted to a leaderboard. The locked evaluation remains sealed. These local development scores cannot be compared directly with v1's historical Decision Index score of 40.1.

| Model | Synthetic accuracy, 2,688 items | External accuracy, 1,000 items | Raw log loss | Scaled log loss |
|---|---:|---:|---:|---:|
| v1 | 50.78% | **85.2%** | **0.429** | **0.495** |
| v2 · 3,512 | 51.00% | 82.0% | 0.701 | 0.550 |
| v2 · 4,008 | **52.12%** | 82.7% | 0.727 | 0.544 |
| v2 · 5,000* | 51.49% | 83.2% | 0.616 | 0.532 |

Both loss columns refer to the external questions. Lower is better. Each model's temperature was fitted on the same 400 MMLU questions. Scaling preserved every selected answer. The asterisk identifies the replay from 1,000. It is a distinct adapter from the original 5,000 checkpoint.

## What the experiments established

1. **A higher development score did not predict a better release.** All three selected v2 adapters exceeded v1 on the synthetic panel. V1 led on each of the four external sources. The 5,000* accuracy gap versus v1 was −2.0 percentage points, with a paired 95% interval of −3.9 to 0.0. The data leave room for a tie.
2. **More training did not consistently improve this recipe.** The original run fell from 50.52% accuracy at 5,000 to 44.61% at 25,000, while confidence rose from 90.28% to 96.36%. The team stopped after two consecutive declines. The 50,000 figure describes the generated pool.
3. **Calibration depended on the tasks.** Scaling improved all three adapters' external log loss, but their mean confidence fell to about 72% at 82–83% accuracy. For 5,000*, ten-bin calibration error rose from 10.67% to 11.13%. Unscaled v1 had the best external log loss, Brier score and calibration error.
4. **The data contained a predictable answer pattern.** The largest numeric option minus five was the answer on all 12,000 generated code and arithmetic items. This proves that a shortcut was available. We did not establish how much the model relied on it.
5. **The replay was not identical.** Both 5,000 checkpoints used the same underlying examples. They disagreed on 446 of 2,688 synthetic answers. Their scores cannot be treated as independent replications or as a single uninterrupted curve.

## What remains unresolved

The training data, exposure count, adapter implementation and prompt recipe differed between v1 and v2. This experiment does not isolate the cause of the gap or demonstrate a data-efficiency gain. A 96-item prompt comparison found small accuracy gains from repetition for both models, alongside worse log loss. It does not establish that repetition caused v2's overconfidence.

If the work is reopened, the most informative experiment would hold the problems and correct answers fixed while replacing predictable distractors. Compare the original and corrected training sets across matched seeds, with a separate options-only control and a new evaluation panel. No follow-up run is scheduled.

## Evidence

- [Complete synthetic trajectory and audit](experiments/phase16/trajectory.json)
- [Initial external comparison](experiments/phase16/HEAD_TO_HEAD.md) and [all candidate results with paired intervals](experiments/phase16/replay_results.json)
- [Earlier calibration transfer study](experiments/phase16/calibration_results.json) and [three-seed prompt study](experiments/gate4_phase2.md)
- [Original plan](KAS_V2_PLAN.md) and [v1 data description](DATA.md)
