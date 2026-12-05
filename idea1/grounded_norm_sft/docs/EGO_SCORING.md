# EgoNormia scoring entry point (`scripts/score_ego_run.py`)

This is a CPU-only scorer for **completed** full400 B0/B1 Ego runs (plan A5, A5.1). It is a thin
adapter: every metric comes from `grounded_norm_sft.metrics.ego`, and every artifact join comes from
`runtime.ego.load_run_rows` / `check_diag_pairing`. It defines no metric, never generates, and never
reads a model. Nothing has been scored with it yet.

```bash
PYTHONPATH=src python scripts/score_ego_run.py \
  --ids-manifest provenance/egonormia_eval_ids_v1.json --ids-sha256 <frozen manifest sha> \
  --source <final_data.json> --source-sha256 0f19bc41…e225 \
  --sheet-manifest <sheet manifest jsonl> --sheet-sha256 <sha> \
  --seal-a <Seal A file> --seal-a-sha256 <Seal A sha> \
  --b0-manifest <B0 full400 run>/manifest.json --b0-sha256 <sha> \
  --b1-manifest <B1 full400 run>/manifest.json --b1-sha256 <sha> \
  [--b0-diag-manifest <B0 diag32>/manifest.json --b0-diag-sha256 <sha>] \
  [--b1-diag-manifest <B1 diag32>/manifest.json --b1-diag-sha256 <sha>] \
  --out-dir <new directory>
```

Exit codes: 0 means the report was written; 2 means refused (the message names the reason) and no partial report was written.

## Binding (fails closed)

- **Pinned inputs.** The pinned loaders run in production and cannot be overridden from the CLI:
  - `load_ids_manifest`: the 400 frozen IDs, the first 32 (diagnostic) and the first 5 (profiling), with the pinned source SHA and media revision;
  - `load_final_data_1853(verify_pin=True)`: the source must re-derive the frozen order under the locked rule;
  - `load_sheet_manifest`: supplies the common decode failures.
  - Seal A must exist, hash to `--seal-a-sha256`, and record the bound source, frozen-ID,
    sheet-manifest and runtime-pins hashes (the runtime gates' substring contract).

  Synthetic fixtures can only enter through `score_bound`, which tests call directly.
- **Primary runs.** Each run is loaded through `load_run_rows` with its manifest SHA and must satisfy all of these:
  - identity phase `ego_eval` and cohort `full400`, with the arm matching;
  - identity seed `None` for B0 and integer `17` for B1; every row records the same seed;
  - `complete: true` with 0 failures;
  - cohort IDs and order equal to the frozen 400;
  - decode failures equal to the sheet manifest's;
  - identity source, IDs-manifest, sheet-manifest and Seal A hashes equal to the bound values;
  - rows of schema `ego_pred_v1`.

  Profile5 and `ego_profile_preseal` runs are never scored.
- **B0/B1 agreement.** The two runs must share runtime version, pins, templates, token caps and every bound hash.
- **Diagnostic runs (optional diag32).** Each must pass `check_diag_pairing` against its exact
  primary, record `primary_manifest_sha256` equal to that primary's SHA, cover the frozen
  `diagnostic_ids` completely, and have rows of schema `ego_diag_v1`. Its decode exclusions
  must equal exactly the common sheet failures within those diagnostic IDs, and its identity
  and row seeds must match its primary.

## Report contents (`ego_score_report.json` + `per_item_*.jsonl`, write-once)

- **Primary:** native sensible-set IoU under the v1.2 strict terminal-list extraction and the
  registered empty-set convention. This is a custom bounded protocol, not the unchanged official evaluator.
  - Primary contrast: B1 − B0, the paired difference from `contrast_iou` with the existing cluster
    bootstrap. Source groups are used only if verified; otherwise the bootstrap is item-level, and the report says so.
- **Per arm:** set precision, recall and exact match; predicted cardinality; parse, cap-hit and EOS
  rates; empty and None selections; letter emissions; best-action, justification and joint accuracy;
  justification parse rate. All use the existing all-example denominators.
- **Controls:** text-only sensible summaries per arm, and the all-nonempty-actions IoU.
- **Diagnostics (if supplied):**
  - cyclic rotations and the candidate legal-answer scoring, both reusing the primary original-order rows;
  - candidate scoring is a format/mass diagnostic and never the primary;
  - nothing is regenerated or label-conditioned.
- **Provenance:** every bound and run-manifest SHA, the counts (frozen, common decode failures,
  evaluated), the decode-failed IDs, the per-item file SHAs, and the source SHAs of the scorer,
  `metrics/ego.py`, `ego/parsers.py` and `ego/rotations.py`.
- **Wording:** exposed-benchmark transfer. Prior exposure is unknown and substantial, so no
  unexposed-transfer claim is made (`provenance/egonormia_cohort_correction.md`).

Decode failures are a common pre-score exclusion, removed from both arms identically. Invalid model
outputs stay in the denominator and score 0. No item is replaced and no run is subset.

## Tests

`tests/test_score_ego_run.py` uses only synthetic items and IDs. Its run directories are built
through the real `EgoRun` finalize path. It covers:
- complete scoring;
- write-once outputs with provenance;
- profile, incomplete, mismatched, hash-swapped and arm-swapped runs;
- decode-failure and cohort-order binding;
- missing, changed and incompletely bound Seal A files; identity and row seed binding;
- diagnostic reuse and diagnostic refusals;
- extra and missing diagnostic decode exclusions;
- fail-closed candidates;
- the production CLI refusing synthetic inputs.
