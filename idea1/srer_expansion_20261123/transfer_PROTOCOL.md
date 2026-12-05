# SRER transfer execution contract

Prepared without model inference or outcome-based cohort selection. These files do not certify GPU acceptance or completed training.

## Cohorts and endpoints

- VideoNorms: all542 benchmark rows,273English/269Chinese,32connected source groups. Inference input is culture+norm+transcript+eight-frame sheet. Primary is conditional binary NLL for G=adherence/H=violation; hard accuracy secondary. Native G/H answer probability mass and full-vocabulary NLL are reported as diagnostics from the same forward, so conditional normalization does not hide low legal-answer mass. Raw audio is not included. All542 sheets have matching hashes. Existing pinned native CPU references cover all542, at most1097tokens with512visual tokens and answer IDs38/39. New runtime must reproduce each reference.
- EgoNormia: complete1853 candidate input/gold manifests exist. Only the original400 items (348UUID groups) have production-verified pre-action sheets locally. The1453missing-media manifest lists required pre-action paths; these need pinned LFS metadata/download/hash/decode evidence before use. The22earlier JPEG examples are not substitutes. Use existing400 as an explicitly registered fixed fallback if larger media preparation cannot fit the deadline; do not silently shrink a launched cohort.
- Ego primary is original sensible-set IoU, greedy native generation256tokens, same original behavior prompt. It is not H1 joint action/justification accuracy. Gold indices remain zero-based; native parser converts generated1-based indices. Invalid parses score0, validempty/empty scores1. No candidate-scoring replacement or tolerance relaxation.

## Separation and provenance

`data/transfer_*_inputs.jsonl` contain only inference-safe inputs and source/media metadata. `data/transfer_*_gold.jsonl` are scorer-only. The evaluator never loads gold. Description/taxonomy/correctness fields are forbidden. `audit/transfer_preparation.json` contains exact input/gold hashes and outstanding limitations.

The original seed17 schedule was reconstructed from pinned train manifests:1395NormLens examples and4185uniqueNormBank draws. Neither transfer benchmark is a direct training source. An exact8-word ngram screen against those actual selected training texts found zero candidates; this does not prove absence of shorter/semantic/visual/pretraining overlap. Existing full Ego schema validates1853items; UUID grouping yields1075sources rather than paper1077, and the exact original Ego4D metadata join remains unresolved. Prior researcher benchmark exposure must be disclosed.

## New evaluator

`scripts/transfer_evaluate.py` is an isolated wrapper around unchanged native model/processor/serializer/generator primitives. It accepts explicit input cohort/hash and verified original-style native PEFT export. It intentionally rejects H1 final750 checkpoint assumptions and has no98row restriction. It validates:

1. Accepted native summary hash, allscientific-source hashes, all8native acceptance receipts and real9B fixture_mode=False.
2. Exact accepted GPU name/memory/capability, CUDA/Torch/cuDNN, driver, package list and environment hash, plus the saved runtime pins.
3. Passed ordinary PEFT export with two clean reload proofs, original LoRA configuration and processor assets, all3completed epoch checkpoints/261updates, re-derived original dev epoch selection, selected FP32 adapter bytes and reloaded PEFT tensor equality.
4. Exact cohort/media hashes; no missing-item filtering; immutable run identity for resume. Per-example files bind the identity hash. Evaluation cutoff is2026-11-24 18:40:01UTC to preserve3hours for analysis/report.

Required arguments: `--code-root` (accepted isolated runtime port), `--model-dir`, `--processor-dir`, `--acceptance-summary`, `--acceptance-sha256`, `--adapter-dir`, `--export-sha256`, `--training-run`, `--inputs`, `--inputs-sha256`, `--arm B1|H-T|H-R`, `--dataset videonorms|egonormia`, `--max-seconds`, and unique `--output`. The acceptance summary must include `source_sha256`, `port_pins` and `port_pins_sha256`, `hardware`, `environment`, and `native_acceptance {path,sha256}` with sibling `runtime_pins.json`. Full source hash map must equal current src/**/*.py.

For final paired inference use `scripts/transfer_pair.py --baseline <B1output> --target <HToutput> --inputs <frozeninputs> --gold <frozengold> --gold-sha256 <registeredhash> --protocol-lock audit/transfer_three_arm_amendment.json --protocol-lock-sha256 <amendmenthash> --output <pair.json>`. It requires completed per-arm predictions, exact inference/runtime/cohort/source identity match and exact matched training tier/input/profile/initialization, with arm/checkpoint identities legitimately different. It validates the fixed source-group map before calling the cluster bootstrap. H-T versus H-R uses `--baseline-arm H-R` and is confirmatory under the prospective three-arm amendment below. Do not produce an inferential claim by passing unadmitted arbitrary score files straight to generic paired_statistics.

For diagnostic score rows use `scripts/transfer_score.py --dataset ... --gold ... --predictions .../predictions.jsonl --output .../scores.jsonl`. It requires exact gold/prediction identity coverage and returns `{id,group_id,score}` rows compatible with `paired_statistics.py`. Reject nonfinite/unnormalized probabilities rather than renormalizing or dropping examples. Register each final cohort and both paired arms before inference; compare only matched runtimes and cohorts.

## Validation and remaining integration

Seven CPU scorer, matched-pair admission and multiplicity contract tests pass; allnew scripts compile. Preparation ran successfully and verified allmedia bindings and manifest counts. No GPU forward, tokenizer execution with the current accepted port, actual selected export loading, or full inference run has been executed by this preparation task. The training/export agent confirmed B1 uses the shared original native export schema and run identity includes arm/schedule_sha256; all arms export to the same original PEFT-root layout. Parent must review/measure common-runtime inference before launching complete matched comparisons. All8native tests and explicit source binding are required; a renamed status flag alone is insufficient.

## Prospective three-arm amendment (2026-11-24 UTC)

`audit/transfer_three_arm_amendment.json` preserves the original lock and fixes all three arms B1, H-T and H-R on exactly542VideoNorms and400EgoNormia items. Full1853Ego remains a future media candidate, not a selectable replacement cohort. No new SRER transfer outcomes were inspected. User-requested H-T versus H-R is now confirmatory alongside H-T versus B1 on each dataset: four primary tests.

`transfer_statistics.py` preserves the original paired source-cluster sampling, example weighting,20000replicates and seed20261123. It returns98.75% two-sided percentile intervals (0.00625/0.99375 quantiles) for a Bonferroni four-test family at5% family alpha; ordinary95% intervals are descriptive. The family remains four even if a run is incomplete. Approximate bootstrap coverage still depends on source grouping and sample size, especially32VideoNorms groups. VideoNorms improvement is negative H-T minus comparator NLL; Ego improvement is positive IoU. Do not label every task improved if only some adjusted intervals exclude zero in the improvement direction.

`transfer_pair.py` requires the amendment path and exact SHA256, frozen cohort/gold hashes and counts, and matched completed runs. Both B1 and H-R comparisons receive primary labels. Missing cells must remain missing, without complete-case shrinking or a smaller correction family. The evaluator and scorer already accept all three arm identities and do not alter model calls for H-R.

The datasets test norm adherence and contextual action-set judgments; they do not validate broad social intelligence. H-T versus H-R isolates advantage over an equal-cardinality random-mask control, not a strength-matched intervention. Claims remain conditional on one seed and the recorded provenance/exposure limitations.
