#!/bin/bash
#SBATCH --account=bjuv-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --job-name=srer-generation-audit
#SBATCH --time=03:00:00
#SBATCH --array=0-9%4
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/rapid_screen_v1/ncsa_generation_audit_v1/audit-%A_%a.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/rapid_screen_v1/ncsa_generation_audit_v1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 SRER_PAYLOAD=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/rapid_screen_v1/ncsa_generation_audit_v1/payload
unset LD_LIBRARY_PATH
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-audit-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf /scratch/bjuv/ssingh40/mml_final_20261120/runtime_bundle.tar -C "$SRER_LOCAL_ENV"
PYTHON="$SRER_LOCAL_ENV/runtime/bin/python"
test -f PREFLIGHT_COMPLETE
mkdir "cell-${SLURM_ARRAY_TASK_ID}.lock"
SRER_MODE=score
if [ "$SLURM_ARRAY_TASK_ID" -lt 8 ]; then SRER_MODE=generate; fi
timeout --signal=TERM --kill-after=30s 10000 "$PYTHON" -u "payload/$SRER_MODE.py" --config "payload/${SLURM_ARRAY_TASK_ID}.json"
