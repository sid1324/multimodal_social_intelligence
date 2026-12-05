"""Isolated NCSA H200 matched tier; source/model pins unchanged, no pooled hardware."""
from pathlib import Path
import json,hashlib,shutil,os
R=Path(__file__).resolve().parent.parent;F=R/'ncsa_generation_audit_v1';P=F/'payload';P.mkdir(parents=True,exist_ok=True);old=R.parent/'completion_control_v1/payload';remote=Path('/scratch/bjuv/ssingh40/mml_final_20261120');RF=remote/'srer_expansion_20261123/rapid_screen_v1/ncsa_generation_audit_v1';RP=RF/'payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
shutil.copytree(old/'accepted_port',P/'accepted_port',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','._*','.DS_Store'))
f=json.loads((R/'screen_b_full_v1/freeze.json').read_text());ids=f['full_ids'];rows={d['id']:d for d in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())}
for i in ids:
 src=old/'media'/rows[i]['sheet_path'];dst=P/'media'/rows[i]['sheet_path'];dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():os.link(src,dst)
for mode,source in [('generate',R/'generation_full_b_v1_attempt2/payload/worker.py'),('score',R/'screen_b_full_v1/payload/worker.py')]:
 s=source.read_text().replace("P=Path('/payload');W=P/'media'","import os\nP=Path(os.environ['SRER_PAYLOAD']);W=P/'media'").replace("protocol=P/'protocol.json'","protocol=Path(c['protocol'])").replace("torch.cuda.get_device_name(0)!='NVIDIA L40S'","torch.cuda.get_device_name(0)!='NVIDIA H200'").replace('Expected single L40S','Expected single H200').replace('Modal separate from AWS and NCSA','NCSA H200 separate matched generation audit')
 s=s.replace("saved=load_file(str(a.adapter_dir/'adapter_model.safetensors'))","if sha(a.adapter_dir/'adapter_model.safetensors')!=c['adapter_sha256']:raise ValueError('Adapter bytes changed')\nsaved=load_file(str(a.adapter_dir/'adapter_model.safetensors'))")
 (P/(mode+'.py')).write_text(s)
(P/'bridge_references.json').write_text('{}\n')
cells=[]
for k in range(10):
 mode='generate' if k<8 else 'score';arm='B1' if k<9 else 'H-R';subset=ids[k::8] if k<8 else ids
 cells.append({'cell':k,'mode':mode,'arm':arm,'ids':subset})
# Preflight has native first-turn generation repeat and direct/cached/repeated teacher-forcing parity.
pre=[{'cell':'preflight_gen','mode':'generate','arm':'B1','ids':ids[:2]},{'cell':'preflight_B1','mode':'score','arm':'B1','ids':ids[:2]},{'cell':'preflight_HR','mode':'score','arm':'H-R','ids':ids[:2]}]
for cell in cells+pre:
 name=str(cell['cell']);inp=P/(name+'.jsonl');inp.write_text(''.join(json.dumps(rows[i])+'\n' for i in cell['ids']))
 protocol={'stage':'ncsa_generation_audit_v1','ids':cell['ids'],'arm':cell['arm'],'mode':cell['mode'],'tier':'H200 only; do not pool with L40S','first_turn_parser':'original','max_new_tokens':1024};prot=P/(name+'_protocol.json');prot.write_text(json.dumps(protocol,indent=2)+'\n')
 c=json.loads((R/'payload'/f"{cell['arm']}.json").read_text());c.update(code_root=str(RP/'accepted_port'),model_dir=str(remote/'models/qwen35-9b'),processor_dir=str(remote/'srer_expansion_20261123/runs/aws_continuation_attempt3/matched/exports/B1'),adapter_dir=str(remote/'srer_expansion_20261123/runs/aws_continuation_attempt3/matched/exports'/cell['arm']),inputs=str(RP/inp.name),protocol=str(RP/prot.name),output=str(RF/'outputs'/name),adapter_sha256=sha(old/'adapters'/cell['arm']/'adapter_model.safetensors'))
 (P/(name+'.json')).write_text(json.dumps(c,indent=2)+'\n')
(P/'cells.json').write_text(json.dumps(cells,indent=2)+'\n')
manifest={str(p.relative_to(P)):sha(p) for p in P.rglob('*') if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts};(P/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(F/'freeze.json').write_text(json.dumps({'ids':ids,'cells':cells,'preflight':pre,'scope':'complete same518 joint endpoint on a separate matched H200 tier; no L40S outcome pooling','generation':'original native greedy1024, unmodified stopping/parser','comparison':['B1 generation','B1 scored sequential/joint','HR scored sequential/joint'],'no_new_paid_compute':True},indent=2)+'\n')
header='''#!/bin/bash
#SBATCH --account=bjuv-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
'''
body=f'''set -euo pipefail
cd {RF}
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 SRER_PAYLOAD={RP}
unset LD_LIBRARY_PATH
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-audit-${{SLURM_JOB_ID}}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
timeout 600 tar -xf {remote}/runtime_bundle.tar -C "$SRER_LOCAL_ENV"
PYTHON="$SRER_LOCAL_ENV/runtime/bin/python"
'''
(F/'preflight.sbatch').write_text(header+f'#SBATCH --job-name=srer-audit-preflight\n#SBATCH --time=00:30:00\n#SBATCH --output={RF}/preflight-%j.log\n'+body+f'''mkdir preflight.lock
for SRER_CELL in preflight_gen preflight_B1 preflight_HR; do
  SRER_MODE=score
  if [ "$SRER_CELL" = preflight_gen ]; then SRER_MODE=generate; fi
  timeout --signal=TERM --kill-after=30s 900 "$PYTHON" -u "payload/$SRER_MODE.py" --config "payload/$SRER_CELL.json"
done
touch PREFLIGHT_COMPLETE
''')
(F/'array.sbatch').write_text(header+f'#SBATCH --job-name=srer-generation-audit\n#SBATCH --time=03:00:00\n#SBATCH --array=0-9%4\n#SBATCH --output={RF}/audit-%A_%a.log\n'+body+'''test -f PREFLIGHT_COMPLETE
mkdir "cell-${SLURM_ARRAY_TASK_ID}.lock"
SRER_MODE=score
if [ "$SLURM_ARRAY_TASK_ID" -lt 8 ]; then SRER_MODE=generate; fi
timeout --signal=TERM --kill-after=30s 10000 "$PYTHON" -u "payload/$SRER_MODE.py" --config "payload/${SLURM_ARRAY_TASK_ID}.json"
''')
print('Prepared isolated NCSA H200 preflight and dependency-gated10cells; not submitted')
