#!/bin/bash
#SBATCH --job-name=norms-secondary
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-preempt
#SBATCH --array=0-6%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/secondary-%A_%a.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
runtime/bin/python final_study_20261120/scripts/delta_secondary_dispatch.py "$SLURM_ARRAY_TASK_ID"
