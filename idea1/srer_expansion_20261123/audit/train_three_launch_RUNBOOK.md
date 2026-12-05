# Three-arm dependent launch (isolated extension)

No existing queued wrapper or scientific source is changed. New files:
- scripts/train_launch_prepare_three.py
- jobs/train_matched_three.sbatch
- scripts/train_launch_three_tests.py
- jobs/train_profile_hr.sbatch (optional two-hour regular A100 profile; do NOT submit because HR24441716 already exists)

Profiles: B1/H-T24440571 and H-R24441716. Parent must live-verify old main24441617_[0-1] is still pending, cancel ONLY that old study array, verify terminal cancellation, then submit the new array once and persist its job ID. Never leave both arrays runnable.

From remote study parent root:
```sh
sbatch --parsable --array=0-2 --dependency=afterok:24440571:24441716 --kill-on-invalid-dep=yes srer_expansion_20261123/jobs/train_matched_three.sbatch 24440571 24441716 /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/runs/native_acceptance_a10040_24439997/summary.json /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/input_acceptance_24439952.json 43200
```

All three independently verify terminal successful profiles, bind exact original job configs, require unique completed profile per arm, and share byte-identical immutable matched_profile_3arms.json. The measured serial budget includes all three arms with unchanged safety factor and report reserve. A100 driver/environment/input/native checks remain unchanged. Existing claims prevent an old or duplicate main writer from silently coexisting. If the old array started, stop and reconcile rather than replacing its identity.

This is conditional queued training until profile/budget admission succeeds. No results, transfer evaluation completion or AWS feasibility is implied. AWS needs separate native acceptance and all matched arms on that accepted tier.

Resume: use only the relevant array index and append terminal predecessor ID as sixth positional argument. Terminal accounting, predecessor arm/profile SHA, checkpoints and original checkpoint identity must all match. Existing conservative full-budget guard may reject late resumes.

Validation: two new CPU tests for three-arm deterministic atomic merge/immutable rebinding and terminal accounting guards pass; eight existing training contract tests pass. Python compilation and shell syntax checks pass. GPU launch not performed by author.
