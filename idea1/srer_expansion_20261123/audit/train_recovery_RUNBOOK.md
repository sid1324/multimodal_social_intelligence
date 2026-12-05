# Preserve completed B1 profile; recover H-T independently

Profile pair24440571 failed with exit124 after successful B1 artifact creation. Keep this failure and B1 receipt. Do not rerun completed B1, claim pair success, or weaken profile acceptance.

New staged profile wrapper: `jobs/train_profile_staged.sbatch ARM NATIVE_SUMMARY INPUT_RECEIPT`. Default partition is A100 interactive; H-T can use the now-free slot. For a replacement H-R profile use `--partition=gpuA100x8` only after live-verifying and cancelling the previous pending H-R job. Do not modify its queued wrapper or duplicate it.

Stage these dependencies too: `scripts/train_stage_local.sh`, `scripts/train_remap_inputs.py`. The shell checks image-directory size and local free space, extracts the existing source/cache archive locally, and streams images via tar. The remapper retains the initial bound configuration and creates a separate final one, changing only image directory and the two cache index paths. It verifies index digests, validates the launch, and records both configuration digests. The unmodified scientific runner continues checking every image, record, and serialized provenance. No native/operator/runner hash changes.

Recovery main wrapper: `jobs/train_matched_recovery.sbatch B1_PROFILE_JOB HT_PROFILE_JOB HR_PROFILE_JOB NATIVE_SUMMARY INPUT_RECEIPT ALLOCATION_SECONDS [TERMINAL_RESUME_JOB]`. Stage `scripts/train_launch_prepare_recovery.py` too. Array indexes0/1/2 mean B1/H-T/H-R. Main arrays must depend `afterok:NEW_HT_JOB:HR_JOB`; do not put failed24440571 in an afterok dependency. Its existing terminal state is independently checked and saved by the helper. Only B1 has this job-level exception; its actual complete passed artifact, exact original job configuration, and all evidence gates remain mandatory. H-T/H-R require successful job completion and valid artifacts.

All three profiles merge into the same immutable three-arm receipt, preserving original B1 measured startup time conservatively. All three must pass the unchanged measured budget. New staged main jobs use identical content-based identities. Existing claims/checkpoints prevent replacement of scientific work that has already begun. Parent must verify terminal invalid-dependency cancellation of old main24441732 before any replacement submission.

Tests: three CPU tests pass (atomic merge/rebinding, job accounting, remap/hash preservation and corruption rejection); eight existing training-contract tests pass. Python and shell syntax checks pass. No GPU jobs submitted by this author.
