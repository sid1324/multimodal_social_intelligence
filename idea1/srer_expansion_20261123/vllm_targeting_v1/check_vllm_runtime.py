"""Read-only installed-engine compatibility gate. Run inside isolated vLLM env.
Does not load weights, start a server, or execute GPU inference.
"""
import argparse, inspect, json, hashlib
from importlib.metadata import version
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--expected-version',required=True);ap.add_argument('--output',required=True,type=Path);a=ap.parse_args()
actual=version('vllm')
if actual!=a.expected_version:raise ValueError(f'Unpinned engine: {actual} != {a.expected_version}')
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.config import LoRAConfig
source=Path(inspect.getfile(Qwen3_5ForConditionalGeneration))
text=source.read_text()
required=['in_proj_qkv','in_proj_z','in_proj_a','in_proj_b','q_proj','k_proj','v_proj']
missing=[x for x in required if x not in text]
if missing:raise ValueError(f'Projection mapping requires review: {missing}')
config=LoRAConfig(lora_dtype='float32',max_lora_rank=16,max_loras=1)
receipt={'status':'static_installed_runtime_gate_passed_NOT_GPU_acceptance','vllm':actual,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source':str(source),'lora_dtype':str(config.lora_dtype),'still_required':['actual304tensor adapter load/coverage','native input/pixel parity','native/vLLM generation and batch parity','measured throughput']}
with a.output.open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt,indent=2))
