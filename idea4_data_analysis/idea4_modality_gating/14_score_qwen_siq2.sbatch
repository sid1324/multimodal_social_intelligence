#!/bin/bash
#SBATCH --job-name=siq2_qwen
#SBATCH --account=bjuv-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200g
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

# Usage, from /work/hdd/bjuv/areddy4/siq2_gating:
#   sbatch --time=01:00:00 14_score_qwen_siq2.sbatch pilot   # quick test: one, then 24 questions
#   sbatch 14_score_qwen_siq2.sbatch all                     # full run (resumes if rerun)
SUBSET=${1:-staged}

W=/work/hdd/bjuv/areddy4
source $W/miniforge3/etc/profile.d/conda.sh
conda activate vllm

export HF_HOME=$W/hf_cache
export QWEN_MODEL_DIR=$W/models/Qwen3-Omni-30B-A3B-Instruct
export SIQ2_DIR=$W/Social-IQ-2.0-Challenge/siq2
export MEDIA_ROOT=$W
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd $W/siq2_gating
echo "Job $SLURM_JOB_ID on $(hostname), subset=$SUBSET, started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python 14_score_qwen_siq2.py --subset $SUBSET --tp 4
echo "Finished $(date)"
