#!/bin/bash
#SBATCH --job-name=srer-ego-followup
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/ego-followup-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_BATCH=${1:?batch required}
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-ego-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
timeout --signal=TERM --kill-after=30s "$((3500-SECONDS))" "$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/run_ego_batch.py "$SRER_BATCH"
