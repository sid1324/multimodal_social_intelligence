#!/bin/bash
#SBATCH --job-name=srer-order-check
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/mixed_random_order_v1/accept-%A_%a.log
set -euo pipefail
ROOT=/scratch/bjuv/ssingh40/mml_final_20261120
STUDY=$ROOT/srer_expansion_20261123/mixed_random_order_v1
# Reject late starts without allocating a new scientific experiment.
if (( $(date -u +%s) > $(date -u -d '2026-11-27 12:38:40 UTC' +%s) )); then echo 'Late technical start; no training'; exit 3; fi
case ${SLURM_ARRAY_TASK_ID:?} in 0) ARM=baseline;;1) ARM=random;;*) exit 2;;esac
cd "$ROOT"
SRER_ENV=$(mktemp -d /tmp/srer-order-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_ENV"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$STUDY/runs"
timeout --signal=TERM --kill-after=30s 2800 env -u LD_LIBRARY_PATH "$SRER_ENV/runtime/bin/python" -u "$STUDY/payload/train_matched_v2.py" --seed 17 --arm "$ARM" --mode accept --model-dir "$ROOT/models/qwen35-9b" --output "$STUDY/runs/accept_${SLURM_ARRAY_JOB_ID}_${ARM}" --max-seconds 2700
