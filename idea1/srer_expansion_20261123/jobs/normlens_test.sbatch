#!/bin/bash
#SBATCH --job-name=srer-nl-test
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/normlens-test-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_PREFLIGHT_ROOT=srer_expansion_20261123/replication_normlens_v1
[[ -s "$SRER_PREFLIGHT_ROOT/checkpoint_archives/COMPLETE" ]]
[[ -s "$SRER_PREFLIGHT_ROOT/preflight_review.json" ]]
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-nl-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
printf 'START %s\n' "$(date -u +%FT%TZ)"
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
printf 'RUNTIME_READY %s\n' "$(date -u +%FT%TZ)"
for SRER_ARM in B1 H-T H-R; do
  [[ $((3500 - SECONDS)) -gt 950 ]] || { echo 'INSUFFICIENT_JOB_TIME'; exit 124; }
  printf 'TEST_ARM %s %s\n' "$SRER_ARM" "$(date -u +%FT%TZ)"
  timeout --signal=TERM --kill-after=30s 930 "$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/evaluate_normlens_replication.py --config "$SRER_PREFLIGHT_ROOT/${SRER_ARM}_ncsa_test.json"
  "$SRER_LOCAL_ENV/runtime/bin/python" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["status"]=="complete" and p["completed"]==291' "srer_expansion_20261123/runs/normlens_ncsa_replication_v1/$SRER_ARM/progress.json"
done
printf 'ALL_NORMLENS_TEST_COMPLETE %s\n' "$(date -u +%FT%TZ)"
