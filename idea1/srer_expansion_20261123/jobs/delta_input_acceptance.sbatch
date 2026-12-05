#!/bin/bash
#SBATCH --job-name=srer-input-check
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/input-check-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-input-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
mkdir -p "$SRER_LOCAL_ENV/study"
tar -xzf srer_expansion_20261123/audit/native_port_parallel.tar.gz -C "$SRER_LOCAL_ENV/study"
mkdir -p "$SRER_LOCAL_ENV/recovered"
tar -xzf srer_expansion_20261123/audit/srer_source_and_cache.tar.gz -C "$SRER_LOCAL_ENV/recovered"
timeout --signal=TERM --kill-after=30s "$((3500 - SECONDS))" "$SRER_LOCAL_ENV/runtime/bin/python" -u \
 srer_expansion_20261123/scripts/input_acceptance.py \
 --port-root "$SRER_LOCAL_ENV/study/runtime_port" \
 --recovered-root "$SRER_LOCAL_ENV/recovered/multimodal_social_intelligence/grounded_norm_sft" \
 --output "srer_expansion_20261123/audit/input_acceptance_${SLURM_JOB_ID}.json"
