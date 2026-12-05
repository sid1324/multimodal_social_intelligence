#!/bin/bash
#SBATCH --job-name=norms-infer-profile
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/inference-profile-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python3 - <<'PY'
from datetime import datetime, timezone
if datetime.now(timezone.utc) >= datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc):
    raise SystemExit('Timing probe admission deadline reached; no model execution')
PY
timeout --signal=TERM --kill-after=30s 2500s runtime/bin/python \
  final_study_20261120/scripts/profile_secondary_inference.py \
  --profile final_study_20261120/audit/h1-profile-24347871.json \
  --model-dir models/qwen35-9b \
  --output "final_study_20261120/audit/secondary-inference-profile-${SLURM_JOB_ID}.json"
