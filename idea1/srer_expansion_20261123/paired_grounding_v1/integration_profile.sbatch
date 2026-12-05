#!/bin/bash
#SBATCH --job-name=srer-pair-prof
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/paired-full-profile-%j.log
set -euo pipefail
SRER_ARM=${1:?arm required}
SRER_NATIVE=${2:?native summary required}
SRER_INPUTS=${3:?input receipt required}
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-pair-prof-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
mkdir -p "$SRER_LOCAL_ENV/study"
tar -xzf srer_expansion_20261123/audit/native_port_parallel.tar.gz -C "$SRER_LOCAL_ENV/study"
bash srer_expansion_20261123/scripts/train_stage_local.sh "$SRER_LOCAL_ENV"
SRER_TIER=$(basename "$(dirname "$SRER_NATIVE")")
SRER_CONFIG="srer_expansion_20261123/runs/paired_profile_configs/${SRER_TIER}_${SRER_ARM}_${SLURM_JOB_ID}.json"
SRER_OUTPUT="srer_expansion_20261123/runs/paired_integration_${SRER_TIER}/seed17"
"$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/paired_train_bind_config.py \
 --native-summary "$SRER_NATIVE" --input-acceptance "$SRER_INPUTS" \
 --port-root "$SRER_LOCAL_ENV/study/runtime_port" --output-root "$SRER_OUTPUT" \
 --config "$SRER_CONFIG.bound.json" --arm "$SRER_ARM" --mode profile --wall-seconds "$((3400 - SECONDS))"
"$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/paired_train_remap_inputs.py --config "$SRER_CONFIG.bound.json" --output "$SRER_CONFIG" --local "$SRER_LOCAL_ENV" --arm "$SRER_ARM" --mode profile
"$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/paired_train_matched.py --config "$SRER_CONFIG" --arm "$SRER_ARM" --mode profile --check
timeout --signal=TERM --kill-after=30s "$((3500 - SECONDS))" "$SRER_LOCAL_ENV/runtime/bin/python" -u \
 srer_expansion_20261123/scripts/paired_train_matched.py --config "$SRER_CONFIG" --arm "$SRER_ARM" --mode profile
