#!/bin/bash
#SBATCH --job-name=srer-visual-dependence-full
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/visual-dependence-full-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SRER_PROFILE_ENV=$(mktemp -d /tmp/srer-strength-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_PROFILE_ENV"' EXIT
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_PROFILE_ENV"
"$SRER_PROFILE_ENV/runtime/bin/python" - <<'CHECK'
import json,hashlib
from pathlib import Path
s=Path('srer_expansion_20261123');r=s/'runs/visual_dependence_v1/profile/B1';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();v=json.loads((r/'summary.json').read_text());assert v['status']=='complete' and v['n']==1;assert (r/'COMPLETE').read_text().strip()==sha(r/'summary.json');i=json.loads((r/'identity.json').read_text());assert v['identity_sha256']==sha(r/'identity.json');assert i['config_sha256']==sha(s/'visual_dependence_v1/B1_profile.json');assert i['core_sha256']==sha(s/'scripts/visual_dependence_core.py');assert i['script_sha256']==sha(s/'scripts/run_visual_dependence.py');assert i['protocol_sha256']==sha(s/'visual_dependence_v1/protocol.json');eid=json.loads((s/'visual_dependence_v1/protocol.json').read_text())['selected_development_ids'][0];d=json.loads((r/(eid+'.json')).read_text());assert d['clean_repeat_exact'];assert set(d['conditions'])=={'clean','mismatched','blank'}
CHECK
for SRER_ARM in B1 H-T H-R; do
  timeout --signal=TERM --kill-after=30s "$((3500-SECONDS))" "$SRER_PROFILE_ENV/runtime/bin/python" -u srer_expansion_20261123/scripts/run_visual_dependence.py --config "srer_expansion_20261123/visual_dependence_v1/${SRER_ARM}_full.json"
done
"$SRER_PROFILE_ENV/runtime/bin/python" srer_expansion_20261123/scripts/analyze_visual_dependence.py
tar -czf srer_expansion_20261123/visual_dependence_v1/results.tar.gz srer_expansion_20261123/runs/visual_dependence_v1 srer_expansion_20261123/visual_dependence_v1/analysis.json srer_expansion_20261123/visual_dependence_v1/analysis_COMPLETE
sha256sum srer_expansion_20261123/visual_dependence_v1/results.tar.gz > srer_expansion_20261123/visual_dependence_v1/archive_COMPLETE
