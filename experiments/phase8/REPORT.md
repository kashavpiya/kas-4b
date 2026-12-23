# Phase 8 controlled Qwen3.5 continuation

**Advance to independent validation only.** Targeted training raised the fraction of scenarios with both answers correct from 25.26% at the start to 55.73%. It beat the equal-example control by 17.19 percentage points. The benefit was concentrated in two task families.

## Primary comparison

Each seed started from its verified Phase 2 mixed adapter. Each child received 64 updates on 1,024 examples. The two arms used the same order and rotation schedule within each seed. Targeted prompts used 2.78% more training tokens. All evaluations used a single read with matched instructions.

| Seed | Starting | Control | Targeted | Targeted minus control |
|---|---:|---:|---:|---:|
| 2512 | 33/128 | 47/128 | 70/128 | +17.97 pp |
| 2513 | 33/128 | 44/128 | 72/128 | +21.88 pp |
| 2514 | 31/128 | 57/128 | 72/128 | +11.72 pp |
| Mean | 25.26% | 38.54% | 55.73% | +17.19 pp |

The paired 95% interval for targeted minus control was +10.42 to +23.96 points. Against the starting adapters the gain was +30.47 points (+24.22 to +36.98). The bootstrap averaged seed differences per scenario before resampling 32 scenarios within each of four skills 10,000 times. Intervals condition on these seeds and task families.

## Regression checks

| Single-read accuracy | Starting | Control | Targeted |
|---|---:|---:|---:|
| Ordinary instructions, 128 | 64.84% | 72.14% | 66.67% |
| Changed instructions, 128 | 41.15% | 48.44% | 73.18% |
| MMLU development, 312 | 72.97% | 75.43% | 74.89% |
| CommonsenseQA development, 128 | 69.01% | 68.49% | 70.57% |

The [frozen criteria](README.md) were met. Both primary intervals excluded zero in favor of targeted training. Ordinary instructions and both external checks improved on the starting means. The control still led targeted by 5.47 points on ordinary instructions and 0.53 points on MMLU. The external sets were reused, so these are regression checks only.

## Both instructions correct by skill

| Skill | Starting | Control | Targeted |
|---|---:|---:|---:|
| Rule exceptions | 15.63% | 43.75% | 95.83% |
| Identifier matching | 57.29% | 58.33% | 91.67% |
| Fraction comparisons | 13.54% | 39.58% | 23.96% |
| Inventory arithmetic | 14.58% | 12.50% | 11.46% |

Development scenarios and wording were held out, but the generators were shared. High scores may reflect template cues. Next, freeze independently authored task families with different representations, neutral uses of negative words, and comparable positive and reversed instructions. Retain arithmetic and fraction checks. Compare all three conditions before increasing training volume.

## Verification

All three starting adapters exactly reproduced 1,320 earlier probability vectors. Six child adapters passed checks for finite weights, matching hashes and configs, 64 finite optimizer steps and training token totals. All nine evaluations passed ID, label, probability and sample replay checks across 6,264 predictions. The test suite passed 99 tests. No locked data was used.

[Per-seed metrics and hashes](results.json) · [Frozen plan](plan.json)
