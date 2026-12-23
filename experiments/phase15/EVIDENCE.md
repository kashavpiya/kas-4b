# Kas-4B v2 evidence review

Use [the comparison report](REPORT.md) for model selection. This review records which findings survived a change of data or task. Several phases reuse checkpoints and development rows. Counting those comparisons as independent replications would overstate the evidence.

## Training

| Evidence | Interpretation for the next experiment |
|---|---|
| [Phase 1 pilot](../gate4/README.md) and [Phase 2 replication](../gate4_phase2.md) | Mixed option-map training improved remapped CommonsenseQA by 31.83 points on Qwen3 and 24.00 on Qwen3.5. Ordinary repeated accuracy changed by +1.67 and 0.00 points. Keep mixed training as a robustness candidate. |
| [Phase 3 development](../phase3/REPORT.md) | On eight MMLU subjects, Qwen3.5 mixed reached 83.33% but exceeded its exact control by only 0.26 points. The ranking alone did not justify scale-up. |
| [Phase 6 audit](../phase6/REPORT.md) and [Phase 7 data](../phase7/REPORT.md) | All adapters missed 84 questions across both reads. Review found ambiguity and potential key defects. Preserve the original scores and exclude evaluation items from training. |
| [Phase 8 continuation](../phase8/REPORT.md) | Targeted pairs improved both-correct accuracy by 17.19 points over control inside the generator families. Inventory arithmetic stayed weak. |
| [Phase 9 transfer](../phase9/REPORT.md) | Across new families the targeted advantage was 2.78 points, with a 95% interval of −3.47 to +9.72. The result did not justify scaling the same recipe. |

## Inference

| Evidence | Decision |
|---|---|
| [Phase 4 reading](../phase4/REPORT.md) and [Phase 5 routing](../phase5/REPORT.md) | Repeating increased targeted-parent accuracy by 2.43 points in one screen with uncertainty spanning zero. Selective rereading missed its criteria in another. Retain the existing engine setting and keep a single-read baseline in research. |
| [Phase 10 diagnostics](../phase10/REPORT.md) and [Phase 11 arithmetic](../phase11/REPORT.md) | Supplying correct arithmetic results alongside expressions improved targeted accuracy by 23.26 points. Externally computing answers changes the task. Report it separately from unaided performance. |
| [Phase 12 position](../phase12/REPORT.md) | First-slot accuracy fell 40.92 points below later slots on targeted adapters despite balanced letters. Two passes failed the accuracy criteria. Keep the original single-call budget. |
| [Phase 13 layout](../phase13/REPORT.md) and [Phase 14 validation](../phase14/REPORT.md) | Per-line options looked promising in synthetic tasks. On fresh conventional items, the single-read difference was +1.04 points with an interval crossing zero. Repeated prompts lost 2.60 points. Retain inline JSON. |

## Boundaries

The selection screen uses a restricted choice scorer. It does not measure free-form chat, abstention, code execution, or official benchmark performance. The product question and the research comparison of reordered versus repeated inference require separate decision rules. A candidate can improve over v1 without establishing that option reordering or a particular continuation caused the gain.
