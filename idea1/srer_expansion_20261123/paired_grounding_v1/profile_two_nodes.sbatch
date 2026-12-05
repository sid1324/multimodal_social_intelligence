#!/bin/bash
#SBATCH --job-name=srer-pair-profiles
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/paired-two-profile-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --gpus-per-task=1 bash srer_expansion_20261123/paired_grounding_v1/profile_node.sh
