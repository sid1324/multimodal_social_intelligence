#!/bin/bash
set -euo pipefail
SRER_WAVE=${1:?wave path}
SRER_ROLE=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["tasks"][int(sys.argv[2])]["role"])' "$SRER_WAVE" "$SLURM_PROCID")
exec >"srer_expansion_20261123/audit/paired-train-${SLURM_JOB_ID}-${SRER_ROLE}.log" 2>&1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-paired-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
mkdir -p "$SRER_LOCAL_ENV/study"
tar -xzf srer_expansion_20261123/audit/native_port_parallel.tar.gz -C "$SRER_LOCAL_ENV/study"
bash srer_expansion_20261123/scripts/train_stage_local.sh "$SRER_LOCAL_ENV"
SRER_PREDECESSOR=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["tasks"][int(sys.argv[2])].get("predecessor", ""))' "$SRER_WAVE" "$SLURM_PROCID")
SRER_MODE=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["tasks"][int(sys.argv[2])]["mode"])' "$SRER_WAVE" "$SLURM_PROCID")
SRER_ARGS=()
if [[ -n "$SRER_PREDECESSOR" ]]; then SRER_ARGS+=(--predecessor "$SRER_PREDECESSOR"); fi
SRER_SECONDS=$(python3 -c 'import datetime,time,sys;print(int(min(3300-int(sys.argv[1]),datetime.datetime(2026,11,25,16,42,27,tzinfo=datetime.timezone.utc).timestamp()-time.time()-120)))' "$SECONDS")
if (( SRER_SECONDS < 300 )); then echo 'Insufficient time before fixed cutoff'; exit 2; fi
timeout --signal=TERM --kill-after=30s "$((SRER_SECONDS+60))" "$SRER_LOCAL_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/paired_parallel_run_v2.py --wave "$SRER_WAVE" --role "$SRER_ROLE" --mode "$SRER_MODE" --port "$SRER_LOCAL_ENV/study/runtime_port" --local "$SRER_LOCAL_ENV" --seconds "$SRER_SECONDS" "${SRER_ARGS[@]}"
