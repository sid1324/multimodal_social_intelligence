#!/usr/bin/env bash
# Usage: bash aws_acceptance.sh PYTHON ISOLATED_PORT OUTPUT_PARENT
# Prerequisites: relocated pinned Delta runtime with Python 3.11.6; unchanged
# study-root layout (models, final_study data, recovered provenance and manifests).
# ISOLATED_PORT must be a fresh copy, never the shared runtime_port. No installs,
# downloads, driver changes or scientific training are performed here.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo 'Usage: aws_acceptance.sh PYTHON ISOLATED_PORT OUTPUT_PARENT' >&2
  exit 2
fi
runtime_python="$1"
export SRER_PORT_ROOT="$2"
attempt_root="$3"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -e "$attempt_root" ]]; then
  echo 'Refusing an existing attempt directory' >&2
  exit 2
fi
mkdir -p -- "$attempt_root"
"$runtime_python" -u "$script_dir/aws_runtime_inventory.py" \
  --output "$attempt_root/inventory.json"
"$runtime_python" -u "$script_dir/native_acceptance_aws.py" \
  --inventory-log "$attempt_root/inventory.json" \
  --output "$attempt_root/native" --hardware-tier aws_l40s_feasibility
# Native completion still requires independent review, full input acceptance,
# matched complete-update/worst-case/dev timing, and budget admission.
