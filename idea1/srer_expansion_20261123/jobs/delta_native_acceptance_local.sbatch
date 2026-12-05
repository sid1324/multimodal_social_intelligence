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
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/native-accept-local-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-native-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
echo "SRER_STAGE_START $(date -u +%FT%TZ)"
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
echo "SRER_STAGE_DONE $(date -u +%FT%TZ)"
mkdir -p "$SRER_LOCAL_ENV/study"
tar -xzf srer_expansion_20261123/audit/native_port_parallel.tar.gz -C "$SRER_LOCAL_ENV/study"
export SRER_PORT_ROOT="$SRER_LOCAL_ENV/study/runtime_port"
timeout --signal=TERM --kill-after=30s "$((3500 - SECONDS))" "$SRER_LOCAL_ENV/runtime/bin/python" -u \
  srer_expansion_20261123/scripts/native_acceptance.py \
  --inventory-log srer_expansion_20261123/audit/gpu-check-local-24438986.log \
  --hardware-tier a10040_feasibility \
  --output "srer_expansion_20261123/runs/native_acceptance_a10040_${SLURM_JOB_ID}"
