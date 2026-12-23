# Matched reading experiment

Frozen before scoring. Compare once_lastmap with exact_lastmap on all six Qwen3.5 adapters from Phase 2. Both formats have the same system message, final-map instruction, options and gold label. Only the repeated payload and separator differ. Alternate timing order by item. Use batch one, warm up each adapter, synchronize the output, exclude tokenization and report median and p95 milliseconds.

Primary outcome is repeated minus single accuracy on the mixed recipe. Use 12 previously unused MMLU validation subjects with 16 questions each, selected by ID after the Phase 3 lexical exclusions including all Phase 3 items. Average paired differences over seeds 2512–2514 per item and resample subjects then questions 10,000 times with seed 2512. Recommend repetition for broader testing if the gain reaches one percentage point and the 95% interval is above zero. Otherwise retain single reading as the lower-cost comparison and defer promotion. Report the exact-trained control separately, plus an exploratory 64-item CommonsenseQA check. No automatic training scale-up.

Report multiclass Brier score, negative log likelihood and top-label expected calibration error using ten equal-width confidence bins pooled over the three fitted seeds (last bin includes 1). Lower is better. Calibration is descriptive. Data share public sources with Phase 3 and pretraining overlap is unknown. Keep locked data sealed.

Use the local inputs from the Phase 3 protocol. Run python -m experiments.phase4.prepare, then experiments.phase4.score and experiments.phase4.report as modules.
