#!/bin/bash
#SBATCH --job-name=norms-vn-base
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/vn-base-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
runtime/bin/python - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('final_study_20261120/audit/videonorms_eval_input_check.json').read_text())
assert r['accepted']==392 and r['max_tokens']<=1280 and r['model_inference'] is False
PY
runtime/bin/python final_study_20261120/scripts/evaluate_videonorms.py \
  --model-dir models/qwen35-9b \
  --profile final_study_20261120/audit/h1-profile-24295629.json \
  --output final_study_20261120/runs/delta_videonorms_base_v1 \
  --max-seconds 1650
