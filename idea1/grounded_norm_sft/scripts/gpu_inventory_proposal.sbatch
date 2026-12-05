#!/bin/bash
# REVIEW SCRIPT, stage 1 of 2 (docs/BASELINE_PROFILE_PROPOSAL.md). UNAPPROVED; fails closed.
# Inventory only: nvidia-smi + installed torch/CUDA facts + a basic CUDA context probe.
# No model weights, no Transformers/PEFT, no data, no inference/training, never writes pins.
# Never submits or downloads. Production runs use the script `runtime render-job` writes against a
# write-once launch file carrying a real ledger reservation; this file shows the guarded sequence.
#SBATCH --account=cis260338p
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:h100-80:1
#SBATCH --time=00:05:00
#SBATCH --job-name=gn-gpu_inventory-review
set -euo pipefail

ROOT=/ocean/projects/cis260338p/ssingh40/grounded_norm_sft
PY="$ROOT/.venv-runtime/bin/python"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=src

: "${GN_LAUNCH:?set GN_LAUNCH to the render-job launch file; refusing}"
case "$(basename "$GN_LAUNCH")" in
  launch_gpu_inventory_*.json) ;;
  *) echo "refusing: $GN_LAUNCH is not a render-job gpu_inventory launch file" >&2; exit 2 ;;
esac
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing: not inside a Slurm job" >&2; exit 2; }

# 1. Minimal inventory gates (approval envelope hash, reservation, allocation/partition/gres/time, Slurm
#    environment). Model/runtime pins are intentionally NOT required here; model phases still require them.
"$PY" -m grounded_norm_sft.runtime gates --launch "$GN_LAUNCH"
# 2. Inventory receipt (exit 5 = incompatibility recorded, e.g. torch build vs driver; no substitution).
"$PY" -m grounded_norm_sft.runtime inventory --launch "$GN_LAUNCH"
