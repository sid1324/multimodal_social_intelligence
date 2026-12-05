"""Bounded CPU-only installed vLLM audit; no weights or project data uploaded."""
import json
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parent
app=modal.App('srer-vllm-compatibility-v1')
image=modal.Image.debian_slim(python_version='3.12').pip_install('vllm==0.34.0')
@app.function(image=image,cpu=1,memory=4096,timeout=180,retries=0,min_containers=0,max_containers=1,scaledown_window=2)
def inspect_runtime():
 import importlib.metadata,hashlib
 from pathlib import Path
 d=importlib.metadata.distribution('vllm')
 p=Path(d.locate_file('vllm/model_executor/models/qwen3_5.py'))
 s=p.read_text()
 names=['in_proj_qkv','in_proj_z','in_proj_a','in_proj_b','q_proj','k_proj','v_proj','out_proj','o_proj']
 return {'version':d.version,'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'projection_mentions':{n:n in s for n in names},'source':s,'gpu_tested':False,'training_started':False}
@app.local_entrypoint()
def main():
 (ROOT/'compatibility.lock').mkdir()
 result=inspect_runtime.remote()
 (ROOT/'qwen3_5_vllm.py').write_text(result.pop('source'))
 (ROOT/'compatibility_receipt.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
