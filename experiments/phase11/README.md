# Phase 11 arithmetic and position protocol

Frozen before scoring. Use nine Phase 8 adapters on 48 fresh four-option sets, 12 per operation. Exclude exact expression strings and unordered result sets from Phase 10. Individual values may recur. Multiplication permits factors through 20 to supply enough unused expressions. Operations have different items.

Every set uses one question with three displays (expressions, expressions with supplied results, results only). Rotate each display through all four cyclic shifts. Every option occupies each letter once. This covers four of 24 possible permutations. Use single-read once_lastmap.

Primary contrast on targeted adapters is annotated minus expression accuracy averaged across rotations and seeds within each set. Bootstrap sets within each operation 10,000 times with seed 2512. Prioritize testing computation support if the 95% interval is above zero. Correct results are supplied externally. This does not measure generation of intermediate work.

Report accuracy by gold position, fraction correct at all four positions, fraction selecting the same length throughout, stable wrong fraction, and disagreement across six pairs of rotations. Compare adapter conditions descriptively. Keep rotations and seeds paired. No promotion, training or locked evaluation.

Run design, score and report as modules under experiments.phase11 with the local Phase 8 adapters and Qwen3.5 base.
