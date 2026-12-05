# Proposal: GPU inventory, then first native Qwen3.5-9B synthetic B1 profile (UNAPPROVED)

**Status: proposal for user review only. Nothing here has been run.** No budget approval, approval
envelope or ledger reservation exists. `psc.approved_su_budget` is null. The authorization fields in
both configs are null, so the runtime gates refuse both. Current state:
- **Model stage: partial.** CPU tests and the tiny native fresh-reload test are being run by the manager.
- **Linux/CUDA 13 node driver: unknown.**
- **Runtime pins:** every `runtime_gates_open` field is still null, including `gpu_driver` and `cuda`.

## Why two stages

The model phases require a pinned `gpu_driver`, but that value can only be observed on an allocated
node. To break that circularity, a separate **inventory-only** phase (`gpu_inventory`) goes first:
- **It needs:**
  - the approval envelope (which requires the user-granted `psc.approved_su_budget`);
  - a single-use ledger reservation;
  - the exact allocation/partition/gres/time;
  - Slurm identity.
- **It does not need the model/runtime pins** — it produces the evidence for them.
- **It cannot carry model or data sections**, so it cannot be repurposed as a model launch.

Every model phase, including profile, still requires all pins to be closed.

## One approval envelope: 1.0 SU total for both jobs (and any retries)

| Stage | Config / script | Phase | Slurm limit | Max SU |
|---|---|---|---|---|
| 1 | `configs/gpu_inventory_proposal.json`, `scripts/gpu_inventory_proposal.sbatch` | `gpu_inventory` | 1× H100-80, 5 min | 5/60 × 2 = **1/6** |
| 2 | `configs/baseline_profile_proposal.json`, `scripts/baseline_profile_proposal.sbatch` | `gpu_profile_preseal` | 1× H100-80, 25 min | 25/60 × 2 = **5/6** |

- Shared settings: account `cis260338p`, partition `GPU-shared`, `--gres=gpu:h100-80:1`.
- The proposed envelope (`total_su 1.0`, with the per-phase ceilings above) is in the profile config under `_proposal.approval_envelope_proposed`.
- The rate of 2 SU per GPU-hour must be confirmed by the user/PSC.
- The ledger counts both reservations and every retry against the 1.0 SU total. With both jobs reserved in full there is no retry headroom, unless `sacct` settlement records lower actual use.
- Slurm `--time` is the hard per-job bound.

## Stage 1 — inventory (5 min)

**What it records** (`runtime inventory`), as one write-once JSON receipt with a SHA256 sidecar:
- `nvidia-smi` driver/device query and the full `nvidia-smi` output;
- `torch.__version__`, the installed torch distribution version, `torch.version.cuda`, cuDNN;
- `torch.cuda.is_available()`, device count and device properties;
- a basic CUDA context probe: allocation, kernel, a small BF16 matmul, synchronize.

**What it does not do:**
- It does not import Transformers or PEFT, load weights, read data, run inference or train.
- It never writes pins.

**Incompatibilities:**
- The installed torch must equal `inventory.expected_torch_version`, which root fills in from the Linux CUDA 13 environment. It is used exactly as installed; nothing is substituted.
- A mismatch or a failed CUDA probe is still recorded, with `status: "incompatible"` (exit 5).

**Afterwards:** the parent reviews the receipt for driver/CUDA compatibility. A Claude session then updates `configs/runtime_pins.json` in a separate, reviewed edit. Nothing writes hardware pins automatically.

## Stage 2 — synthetic profile (25 min)

**Launch conditions:** only after stage 1 has been reviewed and the pins updated.

**Work:**
- `profile.scope = "synthetic"`: runtime-generated images and text. No dev, test, Ego or real train data is read.
- Goal: `max_updates = 2` complete 16-example B1 updates, using the weighted NormLens + NormBank objective.
- Adapters are discarded; no checkpoint is kept.

**Time budget:**
- `stop_margin_minutes = 5` leaves 20 usable minutes.
- `first_update_reserve_minutes = 15` is a conservative policy value, not a throughput estimate.
- So if model load and setup take longer than about 5 minutes, no update starts.
- In that case the receipt says `status: "incomplete"` with `requested_updates`/`completed_updates` and `stop_reason: "time cap"` (exit 4). This is reported honestly; no result is fabricated.

**What it establishes** (if completed): on one H100-80, the pinned load path, a native BF16 forward/backward with FP32 LoRA, and synthetic complete-update time and peak memory.

**What it does not establish:** real-image or Ego throughput, Ego decode, the full horizon or learning-rate schedule, or any accuracy or dev/test/Ego result.

## Future commands (do not run until approved and the prerequisites are closed)

```bash
cd /ocean/projects/cis260338p/ssingh40/grounded_norm_sft
PY=.venv-runtime/bin/python; export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

a. The executor records the user's explicit approval in `approvals/<id>.json`, using the proposed envelope with `approval_id`/`approved_by`/`approved_at` filled. The user does not hand-write JSON. Then:
```bash
sha256sum approvals/<id>.json
```
b. **Stage 1.** Copy the inventory config to a template, set `approval_path`/`approval_sha256` and `expected_torch_version`, then check, reserve (1/6 SU) and render. Rendering never submits.
```bash
$PY -m grounded_norm_sft.runtime gates --launch launch/inventory_template.json --no-env --no-reservation
$PY -m grounded_norm_sft.runtime render-job --template launch/inventory_template.json --out-dir launch/rendered
```
c. A human/root reviews the rendered sbatch and submits it. After the job, settle it from `sacct`:
```bash
$PY -m grounded_norm_sft.runtime settle --approval approvals/<id>.json --reservation <rid> --consumed-su <X> --source "sacct <jobid>"
```
d. The parent reviews `runs/gpu_inventory/gpu_inventory_<rid12>/inventory.json`. The pins are updated in a separate reviewed edit.

e. **Stage 2.** Same flow with `configs/baseline_profile_proposal.json`: `gates`, then `render-job` (reserves 5/6 SU), then human submission, then `settle`, then `ledger-summary`.

The review scripts refuse unless `GN_LAUNCH` is a render-job launch file for their phase, they are running inside Slurm, and the phase's full gate check passes. They never submit or download anything.
