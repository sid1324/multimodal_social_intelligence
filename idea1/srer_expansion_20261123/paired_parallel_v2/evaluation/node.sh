#!/bin/bash
set -euo pipefail
SRER_ROLE=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["roles"][int(sys.argv[2])])' "$1" "$SLURM_PROCID")
exec >"srer_expansion_20261123/audit/paired-eval-${SLURM_JOB_ID}-${SRER_ROLE}.log" 2>&1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-paired-eval-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
mkdir -p "$SRER_LOCAL_ENV/study"
tar -xzf srer_expansion_20261123/audit/native_port_parallel.tar.gz -C "$SRER_LOCAL_ENV/study"
cp srer_expansion_20261123/runs/native_acceptance_a10040_24439997/runtime_pins.json "$SRER_LOCAL_ENV/study/runtime_port/configs/runtime_pins.json"
SRER_SECONDS=$((3300-SECONDS))
if (( SRER_SECONDS < 360 )); then exit 2; fi
timeout --signal=TERM --kill-after=30s "$((SRER_SECONDS+60))" "$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/paired_eval_role.py --role "$SRER_ROLE" --port "$SRER_LOCAL_ENV/study/runtime_port" --seconds "$SRER_SECONDS"
