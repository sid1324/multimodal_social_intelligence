#!/bin/bash
#SBATCH --job-name=srer-normalized-full
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/normalized-full-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_PROFILE_ENV=$(mktemp -d /tmp/srer-strength-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_PROFILE_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_PROFILE_ENV"
for SRER_ARM in B1 H-T H-R; do
  timeout --signal=TERM --kill-after=30s "$((3500-SECONDS))" "$SRER_PROFILE_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/run_normalized_probe.py --config "srer_expansion_20261123/normalized_probe_v1/${SRER_ARM}_full.json"
done
