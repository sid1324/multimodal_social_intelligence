#!/bin/bash
#SBATCH --job-name=srer-native-accept
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/native-accept-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
timeout --signal=TERM --kill-after=30s 3300s runtime/bin/python \
  srer_expansion_20261123/scripts/native_acceptance.py \
  --inventory-log srer_expansion_20261123/audit/gpu-check-24429621.log \
  --output "srer_expansion_20261123/runs/native_acceptance_${SLURM_JOB_ID}"
