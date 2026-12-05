# Round 1 disposition

Accepted: modality-claim correction; raw annotation overlap; trained norm-only controls; train-prior baseline; train-only support caches; explicit LoRA decoder allowlist; interleaved token and timestamp gates; native/eager parity; immutable schedules; preprocessing cache and disk budget; deterministic inertness thresholds; magnitude-confounded claim boundary; fixed queue with complete fold0 first.

Modified: use three grouped outer folds, not reviewer suggestion of four/five, to preserve at least three Chinese source uploads per test fold. Choose route mechanically before training/test scores. Fold0-only fallback is explicitly exploratory. Do not claim that pooled bootstrap solves cross-validation training dependence.

Modified: match SFT forward/backward exposure using clean replay with dropout0 and a gradient parity check; no need for an additional fourth trained arm.

Not adopted: reviewer runtime predictions of under an hour per arm and minutes for evaluation are unsupported until profiling. Reviewer phrase that show-disjointness is impossible is too strong; it is possible but not the chosen estimand. Reviewer language about few distinct bootstrap resamples is not a precise reason to reject bootstrap; the actual issue is limited independent source diversity and coverage reliability. No requirement that all intervals exclude zero is used to manufacture a binary success criterion.

New audit: full CSV exists despite empty JSON, but all benchmark clip paths overlap it and annotators can name different norms; keep it out of the bounded core.
