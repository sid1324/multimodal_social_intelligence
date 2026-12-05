# Dependent matched main training launch

This wrapper is ready for the submitting agent to review and submit. No job has been submitted by its author. Pending dependency jobs are **queued main training**, not scientific training progress or results.

Stage these two new files without changing the live profile runner:

- `jobs/train_matched_main.sbatch`
- `scripts/train_launch_prepare.py`

From `/scratch/bjuv/ssingh40/mml_final_20261120`, after checking that no equivalent main array already exists, submit once and persist stdout/job ID in an audit receipt:

```sh
sbatch --parsable --array=0-1 --dependency=afterok:24440571 --kill-on-invalid-dep=yes srer_expansion_20261123/jobs/train_matched_main.sbatch 24440571 /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/runs/native_acceptance_a10040_24439997/summary.json /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/input_acceptance_24439952.json 43200
```

The default allocation is twelve hours on the normal `gpuA100x8` partition; this is an upper bound, not an estimate. If changing `--time`, change the positional seconds to the same value. The launcher also caps actual training to the study deadline minus the existing three-hour evaluation/report reserve and 180 seconds. Late queue starts may fail admission. They must not silently bypass the measured budget.

The interactive A100 partition permits only one pending/running user job and one-hour runs; it is unsuitable for this parallel array. The normal partition shares A100x8 nodes, but actual GPU/driver/environment checks still decide whether each process is on the accepted tier. A different accelerator fails before scientific updates. No H200/A100 pair mixing.

The launcher requires successful terminal profile accounting, exactly one completed B1 profile and one H-T profile, both actual profile-job configurations, matching source/hardware/input identities, and equal initialization. It atomically installs **one shared deterministic matched_profile.json** using a same-filesystem hard link and byte equality, then calls the existing strict config binder. Existing recipe, full261 schedule, original clean dev selection, gradient/input/decoder gates, and conservative serial B1+H-T budget are unchanged. The launcher never fabricates a passed receipt and never submits another job.

A durable per-arm initial launch claim prevents duplicate writers. If admission fails after claiming, retain the claim and inspect the failure; do not delete it and blindly relaunch. Scientific artifacts are stored only in the shared matched output root. Local runtime extraction is deleted on exit.

For a technical interruption, first verify the precise array element is terminal, its run has identity and checkpoint artifacts, and no later continuation is running. Submit only that arm (array index0=B1,1=H-T), adding the terminal predecessor array element as the fifth positional argument, e.g. `244XXXXX_0`. The helper independently checks that predecessor's launch receipt, arm and matched-profile SHA, and passes `--resume` to the original checkpoint verifier. It refuses a fresh launch into an existing arm. A resume uses a new immutable claim linked to its predecessor; never resume a live job.

The existing budget gate conservatively charges the full planned pair again on resume; it can reject a late partial continuation. Do not weaken it silently. An exact remaining-work budget would need a separately reviewed change. Export/evaluation remain separate subsequent actions, after all261 updates and three epoch selections are verified.

Validation: Python compilation and shell syntax passed; two new CPU tests cover immutable shared merge/rebinding rejection and terminal accounting admission. Existing eight training contract tests also pass. No GPU validation of this wrapper is claimed.
