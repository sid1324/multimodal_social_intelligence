"""Bounded hardware inventory only; no model execution or persistent deployment."""
import json
from pathlib import Path
import modal
app=modal.App('srer-attention-inventory-v1')
@app.function(image=modal.Image.debian_slim(python_version='3.11'),gpu='L40S',cpu=1,memory=2048,timeout=120,retries=0,max_containers=1)
def inventory():
    import subprocess,platform,time
    return {'utc_epoch':time.time(),'python':platform.python_version(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True),'status':'hardware_inventory_only_not_scientific_acceptance'}
@app.local_entrypoint()
def main():
    out=Path(__file__).with_name('hardware_receipt.json')
    if out.exists():raise RuntimeError('Existing receipt; do not duplicate inventory')
    result=inventory.remote()
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
