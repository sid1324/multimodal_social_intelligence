# NormLens RGB reaudit job

`configs/normlens_rgb_reaudit_v1.template.json` uses the existing `media_decode`
phase and immutable 60 SU approval; it adds no phase or approval envelope.
The existing launcher and single-job queue reserve 10 minutes on one H100-80
(1/3 SU at 2 SU/hour). Computation is CPU-only and loads no model. The two-minute
stop margin bounds the existing comparison to eight usable minutes.

Root stages `private/legacy_exact_rgb_v1.jsonl` with SHA256
`1785d045f34d9ca719188492dc3f3388e2467c68cb9b230fbacfb36ed6327705`.
The dataset is `data/raw/normlens`; the expected image count is exactly 1742.
The Linux decoder receipt is bound to SHA256
`c7a21536350b7a78376b5baa7f83dfa55cdb215bc5b6b12f872eaea1ec1f0711`.
The gate checks the active Linux Pillow 13.0.0 import path and libjpeg-turbo
against that receipt. The comparison's decoder inventory must match the gate.
No model pins or Seal A are prerequisites.

`python -m grounded_norm_sft.runtime media-decode --launch LAUNCH` calls the
unchanged `data.prepare.compare_legacy(dataset_dir, legacy_path, out_dir, 1742)`.
It writes the existing immutable `legacy_comparison.json`; no pHash, grouping,
split generation, or transformations are added. A blocked comparison or usable
timeout returns `incomplete` (CLI exit 4). Other unexpected errors fail the job.
A reservation-specific immutable runtime receipt lives beside the comparison
directory so it does not obstruct comparison output's empty-directory check.
A retry needs a new reservation; a completed comparison directory is never
reused or overwritten. Only root stages/releases/submits this job through the
existing queue, with the existing approval, ledger, and code-root bindings.
