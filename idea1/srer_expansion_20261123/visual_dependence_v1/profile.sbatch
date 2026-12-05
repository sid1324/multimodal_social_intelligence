#!/bin/bash
#SBATCH --job-name=srer-visual-dependence-profile
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/visual-dependence-profile-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_PROFILE_ENV=$(mktemp -d /tmp/srer-strength-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_PROFILE_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_PROFILE_ENV"
timeout --signal=TERM --kill-after=30s "$((1750-SECONDS))" "$SRER_PROFILE_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/run_visual_dependence.py --config srer_expansion_20261123/visual_dependence_v1/B1_profile.json
