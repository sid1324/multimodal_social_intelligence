# Synthetic B1 profile under the existing 60 SU approval

The accepted inventory `provenance/psc_inventory_49600003.json` (SHA256
`01f0fa875d383e7637a0a92019646c975f05f270aabfcbcc27c294c065a39b93`)
records driver 610.57.04, one H100 80GB, torch 2.14.1+cu130 (distribution 2.14.1),
CUDA 13.0, and a successful CUDA context/BF16 matmul probe. It establishes no
model forward/backward, throughput, accuracy, or data readiness.

Use `configs/baseline_profile_launch_60su_v1.template.json`. The older proposal
and its hypothetical 1 SU envelope are historical; do not instantiate that envelope.
Bind the existing immutable approval and ledger; do not reset or recreate either:

```bash
cd /ocean/projects/cis260338p/ssingh40/grounded_norm_sft
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv-runtime/bin/python -m grounded_norm_sft.runtime render-job \
  --template configs/baseline_profile_launch_60su_v1.template.json \
  --approval approvals/compute_approval_60su_v1.json \
  --out-dir runs/launches
```

Rendering reserves 5/6 SU against the existing phase and cumulative 60 SU caps
and emits a guarded launch JSON and sbatch; it never submits. An unresolved prior
reservation blocks rendering until root reconciles it through the existing ledger API.
Root reviews and submits the generated script separately, then reconciles actual
Slurm usage. No cap changes or new approval are involved.

The 25-minute, one-H100 job requests two complete synthetic B1 updates (seed 17,
16 examples per weighted NormLens/NormBank update), with a five-minute stop margin
and an initial update reserve of 15 minutes. Setup exceeding about five minutes
can leave no time to begin an update. A capped run reports requested/completed
counts honestly (incomplete exit 4); adapters are discarded. No Seal A, rights
attestation, real images, train/dev/test/Ego files, or model download is required
for synthetic profiling. The model path is the pinned local snapshot specified in
the template. This profile cannot establish real-data throughput or accuracy.

## 60-minute retry

Use `configs/baseline_profile_retry60_v1.template.json` for the retry. The
25-minute attempt loaded weights but completed 0/2 updates: after 375 seconds,
the remaining time in its 20-minute usable window was below the 15-minute
initial update reserve. This was an expected time-guard stop, not a CUDA failure.

The retry changes only the time cap to 60 minutes and the explanatory template
note. It retains two requested updates, the 15-minute initial reserve, the
five-minute stop margin, the existing immutable 60 SU approval, and all source
and model pins. It reserves at most 2 SU; prior actual usage of 0.208333 SU plus
this reservation fits the unchanged 3 SU phase cap. Reconcile prior usage through
the existing ledger without resetting it. Root alone stages, renders with the
same approval as above (substituting the retry template), reviews, and submits;
rendering itself never submits.
