> **Historical record — updated distribution December 5, 2026.** See the [current results index](../RESULTS_INDEX.md). The final matched918-item primary evaluation is complete (49.02% baseline,50.44% randomSRER; +1.42pp,95%CI[-0.65,3.42]); its secondary endpoints are incomplete. Earlier pending/running statements and spending limits below describe their dated checkpoints, not live state.

# Status (2026-10-22) — CPU data + metrics milestone

Nothing in this repository has produced a model, training, GPU or benchmark result, and no job
has been launched. The author has only file tools and has executed nothing; every run result
below is a manager/orchestrator receipt.

## Manager receipts (actual CPU runs)

- CPU acceptance (earlier revision): `provenance/cpu_acceptance_20261022.txt` — **83 passed in
  7.42s, no skips**, with the real NormLens/NormBank/legacy paths set. This covers the review-fix
  regression tests (objective, serializer, NormLens/B0-cal/Ego metrics, contact sheets). Later
  revisions have been covered only by targeted runs (listed below).
- Environment: fully isolated `.venv` (`include-system-site-packages = false`) with scoped installs
  incl. torch 2.1.2; the earlier inherited setup was removed before acceptance
  (`provenance/cpu_environment.md`, `provenance/cpu_environment.freeze.txt`).
- Templates: all three Appendix B hashes match; text-only sensible template SHA256
  `ff08f2c78588db8972f8e64928c016be78ed0ea79d0f32fd44cde7740dcc100e`.
- NormLens preparation → `private/prepare_normlens_v1` (immutable): all 1,742 RGB identities equal
  the provisional manifest; 1,982 canonical inputs with matching votes/modes; one pHash edge joins
  2 images → 1,741 groups; splits 1,395 train / 296 dev / 291 test. One former exact-RGB dev record
  moves to train under the pHash merge and is logged as split drift.
- pHash contact sheets → `private/phash_contact_sheets_v1`: 1 group, metadata SHA256
  `b8f65439ad9814e1da5a9c0feba1ae39e52d9d6dabef5dabd5f7fcc82064166d`.
- NormBank preparation → `private/prepare_normbank_v1`: 155,423 rows, 32,059 exact duplicate rows →
  121,963 canonical inputs (97,906 train / 11,950 dev / 12,107 test), 0 cross-split lower copies.
- PSC staging: all 1,742 JPEG byte hashes equal the local source; decoded RGB/pHash at PSC not yet checked.

All NormLens/NormBank outputs are pre-Seal-A and pre-Ego-overlap.

## Ego source revision

Manager receipt: `tests/test_ego.py` + `tests/test_templates.py` 21 passed (targeted run only; the
entire revised suite has not been reported as rerun). The actual `load_final_data_1853` run verified
the pinned source: 1,853 schema-valid records and 0 exclusions. The first 400 / first 5 IDs match
the parent's independent check.


- Ego production source corrected per explicit user instruction. The source is the verified
  1,853-record `analysis1_verified/data/egonormia/final_data.json` (SHA256
  `0f19bc41374bf13b359a55fb65b4ba3e5db5a217c31727bc9ff5b1fa6d32e225`), media revision
  `2937df7fa96d8515417e7b5122fbf8eaeeaeee86`.
  - Raw schema: an object keyed by id with `record["id"] == key`; `correct` and `sensibles` are
    zero-based.
  - The plan v1.2 A1 tuple (1,743-record HF parquet, revision `bc43d57b…`) is historical only. The
    v1.2 plan file itself is unchanged.
- `data/egonormia.py` now has explicit, versioned source schemas:
  - `egonormia_final_data_1853_v1` is production, with a declared base of 0 that cannot be overridden.
  - `egonormia_hf_bc43_1743_historical` requires an explicit base.
  - Schemas are never mixed. A pinned loader checks the SHA256, the record count and id/key equality,
    and reports schema-invalid records instead of dropping them.
  - The locked order breaks ties by ID; a 5-ID profile helper is added.
- The frozen 400 IDs, the cohort correction manifest and media download belong to the media session
  (`provenance/egonormia_eval_ids_v1.json`, `provenance/egonormia_cohort_correction.md`,
  `scripts/egonormia_media.py`); none were modified here.
- Field names `behaviors`/`justifications`/`correct`/`sensibles` are confirmed by the manager's
  actual pinned load (1,853 schema-valid, 0 exclusions); the adapter fails closed otherwise.

## Plan A2.7 overlap closure

Manager receipts:
- After the acceptance fix, `tests/test_overlap.py` 11 passed (7 passed for the first version).
- `load_prepared_normlens` on the real `private/prepare_normlens_v1` loaded 1,982 examples, 1,742
  images and 1,741 groups.
- **Not yet run on real media:** all 400 Ego MP4s are now downloaded and verified (0 failed; receipt
  `private/egonormia_download_receipt_v1.json`, SHA256
  `e3600b4e870e4e23f5b965499786da956c0adc9b14d50e000670d2fa704b6893`). No decode and no overlap
  result exists yet.

Acceptance fix (now covered by the 11 passing tests):
- **Per-entry source identity:** each plan entry must have the pinned repo/revision path and URL
  plus a valid source SHA256 and size, and `total_bytes` must equal the sum.
- **Receipt:** expected sources must equal the plan; verified observed sources must equal expected;
  counts must be consistent.
- **Decode report:** expected sources must equal the plan; `ok` items must have an observed source
  equal to the plan's.
- **Decoder:** versions and pins must equal the v2 protocol pins.
- **Frames:** `frame_indices` must equal the A5 rule for `decoded_frames`; sizes must be positive
  `[w, h]` ints; every repeated index must carry identical identities.
- **Prepared manifest:** an empty manifest, or a group spanning more than one split, is rejected.

The contract below is unchanged:

`gnsft ego-overlap` (`data/overlap.py`, protocol `normlens_ego_overlap/v1`, tests `tests/test_overlap.py`):
- **Ego chain validation:** the frozen manifest must match the accepted SHA256 `51d2b3b3…`, contain
  exactly 400 unique IDs, have a consistent `ids_sha256`, and carry source `0f19bc41…` and media
  revision `2937df7f…`. The plan → download receipt → decode report chain is then checked:
  - every link is re-hashed and must reference the previous one;
  - the decode report must use `egonormia_media/v2` / `egonormia_a5_sheet/v2` and cover all 400 IDs
    in frozen order;
  - statuses must be consistent with the receipt, and counts must match the entries;
  - each decoded item must list 8 frames, and repeated frame indices must carry identical identities;
  - duplicate JSON keys are rejected.
- **NormLens side:** the sidecar-verified prepared manifest, read only.
- **Match rule:** exact RGB identity OR pHash64 Hamming ≤ 4, against each original selected frame
  (`frame_rgb_identity`, `frame_phash`). The pHash field name is an explicit `--phash-field` option.
- **Exclusion:**
  - every matched train/dev group is removed in full;
  - test groups are kept and reported;
  - splits are never changed and nothing is excluded by label.
- **Outputs** (write-once, new directory):
  - post-exclusion manifest;
  - match list, traced to Ego ID, sheet position and frame index;
  - per-example exclusion log;
  - coverage ledger in which decode/download failures are not compared and not replaced;
  - summary with input hashes, before/after counts and an explicit
    `POST_EGO_OVERLAP_COMPLETE|INCOMPLETE_PRE_SEAL_A` status.
- **Limits:** this is a Seal A prerequisite only. It does not approve Seal A, data rights or GPU use,
  and it supports no clean-transfer claim until the overlap policy and coverage are resolved.

## Other sessions' receipts (cited, not edited here)

- **Media/cohort:** 100 tests passed, including pHash on raw selected frames, per the latest manager
  handoff (`provenance/ASTRA_MANAGER_RESUME_HANDOFF_20261022_0448.txt`).
  `provenance/MEDIA_MANAGER_ACCEPTANCE_20261022.txt` is an older snapshot that records 91 passed.
- **Frozen Ego cohort:**
  - manifest SHA256 `51d2b3b34712b5e04f423b3bf01373c4b2b4bf7b8add3776db7a693792c9a079`;
  - 1,853 records, all valid, 0 excluded, 400 selected;
  - exposure: a historical prediction artifact covers all 400 IDs, and 46 of them are in a legacy
    `verified_split200`. No ID is claimed pristine (`provenance/egonormia_cohort_correction.md`).
- **Runtime CPU suite:** 118 passed with no skips across all 8 runtime test files, including the
  inventory tests (`provenance/runtime_cpu_118_stdout_20261022.txt`,
  `provenance/ASTRA_MANAGER_RESUME_HANDOFF_20261022_0448.txt`). An earlier 110-pass receipt
  (`provenance/RUNTIME_CPU_ACCEPTANCE_20261022.txt`) covered a previous revision. The runtime and
  configs sessions own `runtime/`, `configs/` and `docs/BASELINE_RUNTIME.md`.
- **PSC (latest root receipt `provenance/PSC_VERIFICATION_20261022_0920.txt`):** all model assets
  are staged and all 4 shards checked. The Linux runtime install of 61 packages passed `pip check`.
  The user approved 60 SU for midterm essentials, including profiling and retries, on cis260338p,
  one H100 80 GB at a time and at most six hours per job. The executable accounting integration
  is being completed. No GPU jobs or device-compatibility check have run; no 9B weights loaded.

Test suites overlap, so these counts are separate receipts and must not be added together. None of
them is a baseline experiment.

## Baseline eval data artifacts (provisional CPU execution passed)

The real CPU command completed against the existing pre-overlap manifests, producing
`private/eval_manifests_preseal_v1`: dev296/test291 examples, 253 groups in each split, and
2,000 NormBank retention IDs. These artifacts remain PRE_SEAL_A and must be rebuilt from the
final post-overlap manifest; no model predictions or scores were produced.

`gnsft build-eval-manifests` (`data/eval_manifests.py`, tests `tests/test_eval_manifests.py`) builds
the plan A4 inputs that the runtime needs:
- **Image-shuffle maps:** one per held-out split (dev and test), in the format
  `{example_id: {"image", "rgb_sha256"}}`, using the existing `image_shuffle_map` rule.
- **NormBank retention IDs:** produced with the existing `retention_subset`.

It requires explicit manifest paths with SHA256 values (sidecars are checked as well) and refuses:
- a split with fewer than two groups;
- a group that spans more than one split;
- a group with no representative image;
- a near-duplicate or same-image donor;
- duplicate example IDs.

Outputs are write-once and labelled `BASELINE_EVAL_ARTIFACTS_PRE_SEAL_A`. This is not Seal A or
final split clearance, and no scores are computed.

## Midterm report

The lane draft is in `docs/MIDTERM_LANE_REPORT.md`. Its result tables are explicitly UNRUN, and the
section owner is Siddharth Singh; detailed student contributions and other roles remain unknown.

## 60 SU envelope and media_decode phase (authored; not yet run)

`docs/COMPUTE_60SU_RUNBOOK.md` describes the following:
- **Envelope:** the v2 envelope (`configs/compute_approval_60su_v1.template.json`) is bound by SHA256 to
  `provenance/USER_COMPUTE_APPROVAL_20261022.txt`. Its phase sub-caps sum to 60 SU.
- **Ledger:** one approval per ledger with strict replay; one job at a time; 360 minutes per job.
- **Commands:** `approval-instantiate` and `reconcile` (sacct `ElapsedRaw` × 2 SU/h).
- **Launch templates:** an executable inventory launch template, and a guarded, resumable `media_decode`
  phase (profile5 sizing run, then full400).

No job has been submitted, and no SU has been reserved or consumed by this code.

## Open gates

- Data-use: user attestation recorded (`provenance/DATA_USE_ATTESTATION.md`); no independent legal
  certification.
- Ego: the NormLens/Ego overlap exclusion (A2.7) is implemented and tested. All 400 MP4s are
  downloaded and verified, but decode and overlap have not been run, so there is still no
  clean-transfer claim. Any Ego result is exposed-benchmark transfer only.
  - Justification gold = `correct_idx` is now source-verified: `provenance/egonormia_justification_mapping.md`
    cites `eval_api.py` (SHA256 `1db0e485…`, manager-computed) lines 154, 160-161 and 168-169.
- Decoder wheel correspondence is verified for Linux Pillow/PyAV and macOS Pillow; complete
  CPU-environment wheel locking is still outstanding. The decoder verifier's 33 tests passed.
- Compute: allocation `cis260338p`, 60 SU approved under the recorded bounds; no job launched.
- Implementation-defined choices to freeze at Seal A: data-order/NormBank draw seed tags, LR warmup
  indexing, bootstrap draw shape, Ego frame fit rounding.

## Incident note (earlier revision)

The author once overwrote a pre-existing `configs/runtime_pins.json` without reading it. That file
is owned by the runtime session and has not been touched since.
