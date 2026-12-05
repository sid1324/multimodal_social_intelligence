# Reproducing the multimodal course study

The current publication recommendation is **NO-GO**. The completed curriculum comparison favors the identical-data mixture: joint accuracy is 32.00% versus 37.00%, with a curriculum-minus-mixture difference of -5.00 percentage points and a fixed source-group 95% bootstrap interval of [-7.94, -2.13]. This interval is conditional on the three seed/runtime pairs. The separate historical regularizer has a favorable single-seed conditional vote-NLL signal, but no demonstrated overall accuracy benefit or supported novel mechanism.

## Report and evidence

Start with [the final report PDF](output/pdf/study_final_report.pdf) and [the final publication decision](FINAL_PUBLICATION_DECISION.md). The bounded scientific report is final. The baseline is unverified beyond351/400 after NCSA access expired, and the seed17 mixture diagnostic failed its probability-mass check. Final authorship and course-format details require student confirmation. [The requirement audit](audit/completion_audit.json) records completed and missing work without treating missing controls as null results.

The frozen comparison and amendments are in [the execution protocol](EXECUTION_PROTOCOL.md). [The novelty audit](research/NOVELTY_AUDIT.md) and [operator analysis](research/OPERATOR_DISTINCTION.md) distinguish broad prior art from the narrower unvalidated construction. [The artifact inventory](audit/deliverable_inventory.json) identifies the files by checksum; its hashes identify the delivered files; evidence limitations are retained in the requirement audit.

## Reproduce completed results without a GPU

Run these commands from the workspace directory containing `final_study_20261120`, `multimodal_social_intelligence`, and `analysis1_verified`. Use the existing study Python environment and retained frozen input files. The commands create a fresh temporary directory and preserve authoritative results. They do not retrain or perform model inference.

```sh
study_repro_dir=$(mktemp -d /tmp/norms-reproduction.XXXXXX)

final_study_20261120/.venv/bin/python \
  final_study_20261120/scripts/collect_h1_results.py \
  --runs-root final_study_20261120/runs \
  --seed29-43-colab \
  --output "$study_repro_dir/h1_collection.json"

final_study_20261120/.venv/bin/python \
  final_study_20261120/scripts/score_h1.py \
  "$study_repro_dir/h1_collection.json" "$study_repro_dir/h1_analysis.json"

final_study_20261120/.venv/bin/python \
  final_study_20261120/scripts/collect_retention_results.py \
  --runs-root final_study_20261120/runs/colab_secondary_v2 \
  --output "$study_repro_dir/retention.json"

final_study_20261120/.venv/bin/python \
  final_study_20261120/scripts/collect_videonorms_results.py \
  --runs-root final_study_20261120/runs/colab_secondary_v2 \
  --output "$study_repro_dir/videonorms.json"
```

Compare parsed JSON against these references:

| Generated file | Reference in the study directory |
|---|---|
| `h1_collection.json` | `audit/h1_full400_collection.json` |
| `h1_analysis.json` | `audit/h1_full400_analysis.json` |
| `retention.json` | `audit/colab_v2_retention_all7.json` |
| `videonorms.json` | `audit/colab_v2_videonorms_all7.json` |

All four outputs reproduced these reference objects exactly on November 22, 2026; see [the verification receipt](audit/report_reproduction_commands_verified.json). The runtime flag preserves the declared policy: seed17 uses NCSA A100 and seeds29/43 use Colab A100, with matched arms within each seed. The secondary collectors use the complete fourteen-cell Colab tier; the partial H200 tier is separate.

## Interpretation and preservation

H1 asks whether curriculum ordering helps against the matched mixture. It does not test the separate regularizer. Secondary retention and VideoNorms results are descriptive; the VideoNorms intervals have only seven source groups and are unadjusted. Raw acoustic cues are not modeled: inputs use sampled frames and supplied transcripts.

Keep the frozen cohorts, model/checkpoint hashes, prediction sidecars, failed attempts and runtime amendments. Do not select checkpoints, change answer scoring, pool hardware tiers, or change cohorts to improve the result. Source-alone and reverse-order training, regularizer replication, strength matching and mechanism ablation were not completed before the new-training cutoff. Their absence limits the claim; it is not evidence of a zero effect.

The current full secondary archive is recorded in [the completion receipt](audit/colab_secondary_all14_completion.json). All six final checkpoints have a verified NCSA backup. Report revisions and diagnostic archives have separate checksum receipts under `audit/`; NCSA resource closure could not be verified after access expired, and submission metadata requires student confirmation. See `audit/final_resource_closure.json`.
