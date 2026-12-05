#!/bin/bash
#SBATCH --job-name=norms-h200-secondary
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --array=0-13%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/h200-secondary-%A_%a.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
runtime/bin/python final_study_20261120/scripts/delta_h200_secondary_dispatch.py "$SLURM_ARRAY_TASK_ID"
