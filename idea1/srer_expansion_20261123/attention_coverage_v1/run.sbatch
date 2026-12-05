#!/bin/bash
#SBATCH --job-name=srer-attention32
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/attention_coverage_v1/job-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_ATTENTION_ENV=$(mktemp -d /tmp/srer-attention-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_ATTENTION_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_ATTENTION_ENV"
for arm in B1 H-T H-R; do
  timeout --signal=TERM --kill-after=30s 950 "$SRER_ATTENTION_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/run_attention_coverage.py --config "srer_expansion_20261123/attention_coverage_v1/$arm.json"
done
