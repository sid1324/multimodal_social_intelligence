#!/bin/bash
#SBATCH --job-name=srer-paired-eval
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/paired-eval-wave-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
srun --gpu-bind=single:1 --gpus-per-task=1 bash srer_expansion_20261123/paired_parallel_v2/evaluation/node.sh "$1"
