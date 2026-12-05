# Round 2 disposition

Accepted: label-blind pre-freeze checks across the pooled input set, fixed one prompt, dummy-label backward pilots; sealed outer-test scorer; one label-blind reforecast after fold0; all-three-fold claim rule; explicit admission-before-union-before-split order; exact operator semantics; native fused attention plus a one-row correction; frame timing/interleaving assertions;80GB hardware request and24GPUh proposed ceiling; one global retry reserve; frozen inference/support reuse with per-fold access controls; fixed numeric tolerances; language-conditional priors; train/eval prefix identity; nine-versus-three adapter counts;2GPUh bounded NormLens fallback.

Clarification: the prompt/norm inputs have already been inspected during planning and this is a dataset-aware custom adaptation experiment, not a pristine external validation claim. No model outcome selected the plan. Label-free engineering across the pool is disclosed; genuine labels are not used to choose hyperparameters or pilot prompts.

Changed the proposed media preset from8 sparse uniform frames to the native utility at fixed1fps with a fixed resolution and token ceiling, to reduce timestamp ambiguity; this is before any model run. No accuracy-based selection.

Added independently: per-fold dev-only bias calibration of the frozen model, which costs CPU only and separates a prior-shift correction from training. No new trained arm.

Not adopted: unbounded higher parallelism or runtime assumptions. One GPU is the proposed default; additional devices require explicit approval. Cross-validation remains descriptive about sampling uncertainty, not an independence fix.
