#!/bin/bash
# REVIEW SCRIPT for docs/BASELINE_PROFILE_PROPOSAL.md. UNAPPROVED; fails closed.
# Never submits, never downloads. Submission is a separate human/root action. Production runs use the
# script that `runtime render-job` writes, against a write-once launch file that carries a real ledger
# reservation. This file only shows the intended guarded sequence, for review.
#SBATCH --account=cis260338p
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:h100-80:1
#SBATCH --time=00:25:00
#SBATCH --job-name=gn-gpu_profile_preseal-review
set -euo pipefail

ROOT=/ocean/projects/cis260338p/ssingh40/grounded_norm_sft
PY="$ROOT/.venv-runtime/bin/python"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=src

# GN_LAUNCH must be the final launch file written by render-job (launch_gpu_profile_preseal_<rid12>.json),
# never the proposal config.
: "${GN_LAUNCH:?set GN_LAUNCH to the render-job launch file; refusing}"
case "$(basename "$GN_LAUNCH")" in
  launch_gpu_profile_preseal_*.json) ;;
  *) echo "refusing: $GN_LAUNCH is not a render-job launch file" >&2; exit 2 ;;
esac
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing: not inside a Slurm job" >&2; exit 2; }

# 1. Full gate check (approval envelope hash, reservation, pins, job, Slurm environment). Any open gate -> exit 2.
"$PY" -m grounded_norm_sft.runtime gates --launch "$GN_LAUNCH"
# Stage 2 of 2: run only after the stage-1 inventory receipt was reviewed and the pins updated separately.
# 2. Synthetic two-update profile (exit 4 = incomplete at the time cap; reported honestly). The runtime re-runs every gate and marks the reservation started before loading weights.
"$PY" -m grounded_norm_sft.runtime profile --launch "$GN_LAUNCH"
