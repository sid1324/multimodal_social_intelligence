# Baseline launch templates

These files use the existing runtime and immutable 60 SU approval. Root alone renders/submits PSC jobs and maintains the serial chain. No command below creates another approval. `render-job` reserves budget, even though it never submits.

The ready `configs/ego_profile5_launch_v1.template.json` binds the actual successful five-sheet receipt, frozen IDs and annotation source. It runs B0 with null seed, no adapter or Seal A, prompt cap 2048, and runtime-native generation cap 256. Native EOS and assistant terminator remain distinct. Its 30-minute allocation reserves 1 SU; five minutes are held as stop margin and eight minutes as first-item reserve. The measured 375-second setup fits this cap, but generation throughput remains to be measured. This is timing/EOS/length evidence only; never score profile accuracy or treat its sheets as production.

On PSC, from the approved project root, root can render with the current verified immutable snapshot and recorded queue tail:

```bash
.venv-runtime/bin/python -m grounded_norm_sft.runtime render-job \
  --template configs/ego_profile5_launch_v1.template.json \
  --approval approvals/compute_approval_60su_v1.json \
  --code-root "$VERIFIED_CODE_ROOT" --after-job "$CURRENT_CHAIN_TAIL" \
  --out-dir runs/launches/ego_profile5_v1
```

Set those shell variables from actual verified state, not example job IDs. Follow the existing root submission/record-submission/accounting workflow. The rendered script invokes `python -m grounded_norm_sft.runtime ego --launch ...`. Existing approval SHA and reservation are mechanically bound by the renderer. Missing file/hash/pin gates refuse before model load.

The following templates are deliberately blocked by null fields until their evidence exists:

| Template | Required binder evidence |
| --- | --- |
| `b0_dev_launch_v1` | Final NormLens manifest path/hash and image directory; Seal A path/hash |
| `b1_train_launch_v1` | Final NormLens and NormBank manifests/hashes, image directory, Seal A; precommitted epochs (1 or 3), timezone timestamp and profile-based horizon rationale |
| `b1_export_launch_v1` | Final NormLens manifest/hash, image directory, Seal A and dev-selected checkpoint directory |
| `b1_dev_launch_v1` | Same NormLens/Seal A evidence plus verified native adapter export directory |
| `ego_b0_full400_launch_v1` | Production full400 sheet manifest path/hash and Seal A recording pins plus Ego source/IDs/sheets |
| `ego_b1_full400_launch_v1` | Same production/Seal A evidence plus verified native adapter export directory |

Names in the table omit `.template.json`; all are under `configs/`. Preserve hashes and cohort identities. Full400 sheets must come from completed production decode, never profile5. B1 seed 17 is a template choice; bind the seed of the actual selected training run consistently for export/evaluation. Wall-time caps are bounded planning values, not throughput evidence: reassess them against completed profiles and remaining ledger before rendering. Both Ego full400 attempts share the 7 SU phase cap (including retries); all B0/B1 evaluation tasks share their respective phase caps. No sweep is implied.

For CPU-only metadata inspection without reservations:

```bash
PYTHONPATH=src python3 -m grounded_norm_sft.runtime gates \
  --launch configs/ego_profile5_launch_v1.template.json \
  --no-env --no-files --no-reservation
```

The unbound profile template should report only missing approval SHA. Full templates must additionally refuse unresolved gates. This command skips physical file and approval checks and cannot establish remote readiness. Final render and in-allocation gates must pass with real files. Do not fill null fields with fabricated hashes, use `--no-files` for execution, alter the approval, or reset the ledger. Diag32 requires a completed matching full400 primary manifest and is not launched by these templates.
