# 60 SU compute envelope: instantiate, render/reserve, reconcile

Authored by Claude (`claude-opus-5-5`, medium). Nothing here submits a job or has been run on PSC by
the author. The CPU tests are `tests/test_runtime_compute_approval.py` and `tests/test_runtime_media.py`.

## Source of authority

- **User approval:** `provenance/USER_COMPUTE_APPROVAL_20261022.txt`. It sets a 60 SU cumulative ceiling,
  account `cis260338p` only, one H100-80 at a time, at most 6 h per job, and counts profiling, debugging
  and retries against the cap. It excludes a larger hybrid/control sweep.
- **Rate:** 2 SU per H100 GPU-hour (`provenance/PRIMARY_SOURCE_CHECK_20261022_1415.txt`), so 60 SU = 30 GPU-hours.
- **Envelope template:** `configs/compute_approval_60su_v1.template.json` (schema `gn_compute_approval_v2`,
  `approval_id` `gn-midterm-60su-20261022`). The v2 envelope binds to the approval receipt by SHA256. It
  does not depend on `configs/runtime_pins.json` `psc.approved_su_budget`, which another session owns and
  which stays null. If that pin is later set, it is enforced as an additional cap.
- **Historical files:** `configs/gpu_inventory_proposal.json` and `configs/baseline_profile_proposal.json`
  (the old 1 SU proposals) are kept unchanged and are not executable approvals.

## Phase sub-caps

The sub-caps sum to exactly 60 SU. Each phase's wall limit is min(360, 30 × SU), so one job always fits.

| Phase | max SU | max wall (min) |
|---|---:|---:|
| gpu_inventory | 1 | 30 |
| media_decode (CPU decoder on the compute node; no model) | 4 | 120 |
| gpu_profile_preseal | 3 | 90 |
| ego_profile_preseal | 1 | 30 |
| b0_eval | 5 | 150 |
| b1_train | 32 | 360 |
| export_verify | 4 | 120 |
| b1_eval | 3 | 90 |
| ego_eval | 7 | 210 |

B0-cal calibration and all scoring run on CPU and use no SU. A phase cap is a ceiling, not a target.

## Enforced rules

- **Single ledger, single approval:** one append-only ledger per approval, guarded by `fcntl`. Under v2,
  any event for another `approval_id`, a duplicate or missing `event_id`, an unparseable line, nonfinite SU,
  or a changed envelope hash makes replay refuse, and every reservation stops.
- **Cumulative cap:** committed SU (settled consumption, else the full reservation) plus the new reservation
  must stay within 60 and within the phase cap.
- **One job at a time:** reserving is refused while any reservation is unsettled, so one GPU is active at most.
  A rendered job that is never submitted must still be settled at 0 SU.
- **Per-job limits:** 360 minutes at most, and every reservation is single-use, so a retry needs a new reservation.
- **Reconciliation:** the scheduler's `ElapsedRaw` × 2 SU/h × allocated GPUs (0 or 1) is recorded, never guessed.
  The job ID must match the job that started the reservation. Consumption above the reservation is recorded
  as measured and flagged as `over_reservation`.

## Commands (root, on PSC, from the repo root)

```bash
PY=.venv-runtime/bin/python   # any env with the package importable; ledger commands need no GPU
# 1. once: immutable envelope (prints approval_sha256; write-once; never re-run under this approval_id)
PYTHONPATH=src $PY -m grounded_norm_sft.runtime approval-instantiate \
  --template configs/compute_approval_60su_v1.template.json --out approvals/compute_approval_60su_v1.json
# 2. fill authorization.approval_sha256 in a copy of the launch template, then reserve + render (no submit)
PYTHONPATH=src $PY -m grounded_norm_sft.runtime render-job --template <filled template> --out-dir runs/launches
#    -> prints launch file, sbatch script, reservation id and reserved SU; root reviews, then `sbatch <script>`
# 3. after the job ends (or if it was never submitted): reconcile from scheduler accounting
sacct -j <JOBID> -X -n -P -o JobID,ElapsedRaw,AllocTRES,State
PYTHONPATH=src $PY -m grounded_norm_sft.runtime reconcile --approval approvals/compute_approval_60su_v1.json \
  --reservation <RID> --job-id <JOBID> --elapsed-seconds <ElapsedRaw> --alloc-gpus <0|1> --source "sacct <line>"
#    never-submitted render: --job-id never-submitted --elapsed-seconds 0 --alloc-gpus 0 --source "not submitted"
PYTHONPATH=src $PY -m grounded_norm_sft.runtime ledger-summary --approval approvals/compute_approval_60su_v1.json
```

## Ready launch templates

| Template | Phase | Reserved per attempt | Root fills |
|---|---|---|---|
| `configs/gpu_inventory_launch_60su_v1.template.json` | gpu_inventory | 10 min = 0.33 SU | `approval_sha256` |
| `configs/media_decode_profile5_v1.template.json` | media_decode, first 5 frozen IDs | 30 min = 1 SU | `render-job --approval PATH` binds approval SHA; media paths/hashes are filled |
| `configs/media_decode_full400_v1.template.json` | media_decode, fixed frozen 400 | 60 min = at most 2 SU | approval binding; 180 s initial item reserve |

Every template is refused as authored because its nulls are placeholders. Model phases (profile, B0/B1,
export, Ego) additionally stay blocked by the remaining open runtime pins (for example `gpu_driver`) until
the inventory evidence has been reviewed and the pins owner fills them.

## media_decode

- **Gates:** the job runs with `paths.python` = `<remote_root>/.venv/bin/python`, the CPU decoder
  environment. It requires:
  - the v2 approval and a fresh reservation;
  - the Slurm identity;
  - the accepted frozen manifest (SHA256 `51d2b3b3…`) and the verified download receipt (`e3600b4e…`);
  - the plan;
  - a `decoder_wheel_provenance/v1` receipt with status `verified` covering `av` and `pillow`.

  It does not require model pins or Seal A, because decode is their prerequisite. Model, data and Ego-eval
  sections are refused.
- **Execution:** the decode calls `scripts/egonormia_media.py` `decode_resumable` in-process, loaded by file
  path rather than through a shell. Each item is written once as a checkpoint (`items/<id>.json`) with its
  decode seconds.
  - `decode_identity.json` is write-once and binds the receipt, plan, frozen manifest, cohort, decoder
    versions/provenance SHA256, geometry and decode limits. Each checkpoint binds that identity and the
    exact receipt entry; old checkpoints without those bindings are refused. Changed identities require
    a new output directory; existing frame hashes cannot be relabeled under a new decoder protocol.
  - Existing checkpoints are verified, including their receipt/protocol/identity and sheet SHA256, and
    reused; a mismatch stops the run.
  - The decode raises its next-item reserve to the greater of the configured initial reserve and
    1.5 times the slowest observed item duration (including verified checkpoint timings on resume).
    It stops starting new items when `clock + reserve` would pass the job deadline, and
    writes a `decode_progress` report. Exit code 4 means incomplete: render a **new** reservation with the
    same `out_dir` to resume.
- **profile5:** decodes exactly the frozen `profiling_ids` and writes `decode_profile_report` with
  `production: false`. Use its timings to size the full400 job.
- **full400 sizing:** `provenance/psc_decode_profile5_49602118.json` decoded 5/5 successfully,
  with item times 15.746, 0.946, 0.979, 3.641 and 1.325 seconds (mean 4.5274 seconds;
  a naive 400-item extrapolation is about 30.2 minutes). The profile job settled at 42 seconds /
  0.023333 SU. The launch template therefore sets 60 minutes on one H100-80 (at most 2 SU),
  with a 5-minute stop margin and a conservative 180-second initial item reserve. Five samples
  cannot guarantee completion of all 400; retain checkpoint resume within the unchanged cumulative
  media phase cap of 4 SU and the immutable 60 SU approval/ledger.
- **full400:** the `decode_report` (same format and entries as `decode`) is written only once all 400
  entries are checkpointed. Download and decode failures stay explicit entries and are never substituted.
  Only this report feeds `gnsft ego-overlap`.
- **Ego runtime adapter:** after a complete report, use `scripts/egonormia_media.py sheet-manifest`
  with `--report`, `--report-sha256`, `--frozen` and `--cohort full400` (or `profile5` for the distinct
  sizing artifact). It verifies sheet bytes and writes `ego-sheets-<cohort>-<report-hash-prefix>.jsonl`
  beside the report. Use the emitted manifest path/SHA256 in the Ego launch. Progress reports are
  refused. Every frozen ID survives, with download/decode exclusions mapped to the runtime's common
  `decode_failed` status while retaining `source_status` and the original `reason`.
- **Unchanged:** the frame selection, RGB identity, pHash and sheet algorithms.
