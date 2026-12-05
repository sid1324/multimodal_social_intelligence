#!/bin/bash
set -euo pipefail
case "$SLURM_PROCID" in
  0) SRER_ROLE=B1 ;;
  1) SRER_ROLE=H-R ;;
  *) exit 2 ;;
esac
bash srer_expansion_20261123/paired_grounding_v1/integration_profile.sbatch "$SRER_ROLE" /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/runs/native_acceptance_a10040_24439997/summary.json /scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/input_acceptance_24439952.json >"srer_expansion_20261123/audit/paired-profile-${SLURM_JOB_ID}-${SRER_ROLE}.log" 2>&1
