#!/bin/bash
#SBATCH --job-name=srer-main3
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/train-main3-%A_%a.log
set -euo pipefail
SRER_PROFILE_JOB=${1:?profile job required}
SRER_HT_PROFILE_JOB=${2:?H-T recovery profile job required}
SRER_HR_PROFILE_JOB=${3:?H-R profile job required}
SRER_NATIVE=${4:?native summary required}
SRER_INPUTS=${5:?input acceptance required}
SRER_JOB_SECONDS=${6:?allocated job seconds required}
SRER_RESUME_JOB=${7:-}
case "${SLURM_ARRAY_TASK_ID:?use array task 0 B1, 1 H-T, or 2 H-R}" in
  0) SRER_ARM=B1 ;;
  1) SRER_ARM=H-T ;;
  2) SRER_ARM=H-R ;;
  *) echo 'Invalid arm index' >&2; exit 2 ;;
esac
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-main3-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
# Failures preserve shared receipts/checkpoints; only disposable local files are removed.
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
mkdir -p "$SRER_LOCAL_ENV/study"
tar -xzf srer_expansion_20261123/audit/native_port_parallel.tar.gz -C "$SRER_LOCAL_ENV/study"
bash srer_expansion_20261123/scripts/train_stage_local.sh "$SRER_LOCAL_ENV"
SRER_RESUME_ARGS=()
if [[ -n "$SRER_RESUME_JOB" ]]; then SRER_RESUME_ARGS=(--resume-job "$SRER_RESUME_JOB"); fi
"$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/train_launch_prepare_recovery.py \
 --profile-job "$SRER_PROFILE_JOB" --ht-profile-job "$SRER_HT_PROFILE_JOB" --hr-profile-job "$SRER_HR_PROFILE_JOB" --native-summary "$SRER_NATIVE" --input-acceptance "$SRER_INPUTS" \
 --local-inputs "$SRER_LOCAL_ENV" --port-root "$SRER_LOCAL_ENV/study/runtime_port" --arm "$SRER_ARM" \
 --job-seconds "$SRER_JOB_SECONDS" --elapsed-seconds "$SECONDS" "${SRER_RESUME_ARGS[@]}"
