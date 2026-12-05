#!/bin/bash
#SBATCH --job-name=norms-h1-profile
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/h1-profile-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
runtime/bin/python final_study_20261120/scripts/profile_h1_gpu.py --model-dir models/qwen35-9b --output "final_study_20261120/audit/h1-profile-${SLURM_JOB_ID}.json"
