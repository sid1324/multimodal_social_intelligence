#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/srer-study
mkdir audit_aws_setup_lock_v2
exec >aws_setup_handoff.log 2>&1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
START=$SECONDS
until [[ -f runtime_transfer.COMPLETE && -f study_transfer.COMPLETE ]]; do
  if (( SECONDS-START > 7200 )); then echo 'Transfer wait expired; no validation started'; exit 2; fi
  sleep 30
done
PY311=$(/home/ubuntu/srer-tools/bin/uv python find 3.11.6)
# Relocate only this new AWS environment interpreter; package bytes stay unchanged.
ln -sfn "$PY311" runtime/bin/python
ln -sfn python runtime/bin/python3
ln -sfn python runtime/bin/python3.11
python3 - "$PY311" <<'RELOCATE'
import sys
from pathlib import Path
exe=Path(sys.argv[1]).resolve()
p=Path('runtime/pyvenv.cfg')
lines=p.read_text().splitlines()
lines=[('home = '+str(exe.parent)) if line.startswith('home =') else ('executable = '+str(exe)) if line.startswith('executable =') else line for line in lines]
p.write_text('\n'.join(lines)+'\n')
RELOCATE
PORT=/home/ubuntu/srer-study/srer_expansion_20261123/aws_port_attempt1
cp -a srer_expansion_20261123/runtime_port "$PORT"
export SRER_PORT_ROOT="$PORT"
ATTEMPT=srer_expansion_20261123/runs/aws_acceptance_attempt1
mkdir -p "$ATTEMPT"
runtime/bin/python -u srer_expansion_20261123/scripts/aws_runtime_inventory.py --output "$ATTEMPT/inventory.json"
until ! kill -0 2843 2>/dev/null || [[ "$(ps -o stat= -p 2843)" == Z* ]]; do
  if (( SECONDS-START > 7200 )); then echo 'Model download wait expired'; exit 3; fi
  sleep 30
done
runtime/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
pins=json.loads(Path('srer_expansion_20261123/runtime_port/configs/runtime_pins.json').read_text())['model']
root=Path('models/qwen35-9b')
for name,expected in pins['safetensors_shard_sha256'].items():
 h=hashlib.sha256()
 with (root/name).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 assert h.hexdigest()==expected,name
assert hashlib.sha256((root/'config.json').read_bytes()).hexdigest()==pins['config_sha256']
Path('model_transfer.COMPLETE').write_text('Public pinned release hashes verified\n')
PY
runtime/bin/python -u srer_expansion_20261123/scripts/native_acceptance_aws.py --inventory-log "$ATTEMPT/inventory.json" --output "$ATTEMPT/native" --hardware-tier aws_l40s_feasibility
