#!/bin/bash
#SBATCH --job-name=srer-paired-train
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/paired-wave-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
srun --ntasks-per-node=1 --gpus-per-task=1 bash srer_expansion_20261123/paired_parallel_v1/node.sh "$1"
