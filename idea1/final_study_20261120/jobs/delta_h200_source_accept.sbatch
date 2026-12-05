#!/bin/bash
#SBATCH --job-name=norms-source-accept
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/source-accept-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# Disposable technical checks only. Never launches scientific training.
# The runner verifies passed profile, exact device/environment and code identity.
for arm in normbank_only normlens_only videonorms_only; do
  timeout --signal=TERM --kill-after=30s 1100s runtime/bin/python \
    final_study_20261120/scripts/run_h1_source.py \
    --mode accept --arm "$arm" --seed 17 \
    --profile final_study_20261120/audit/h1-profile-24347871.json \
    --model-dir models/qwen35-9b \
    --output "final_study_20261120/runs/h200_source_accept_${arm}_17_${SLURM_JOB_ID}" \
    --max-seconds 600
done
