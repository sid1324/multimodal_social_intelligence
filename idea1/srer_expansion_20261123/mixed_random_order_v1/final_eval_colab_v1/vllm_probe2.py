"""Bounded candidate-engine feasibility probe; success is NOT full acceptance."""
import json,time,traceback,torch
from pathlib import Path

def main():
 R=Path('/content/srer-matched-v1');E=R/'evaluation';O=R/'vllm_probe_attempt2';O.mkdir(exist_ok=False)
 try:
  from vllm import LLM,SamplingParams
  from vllm.lora.request import LoRARequest
  from PIL import Image
  ref=json.loads((E/'profile_baseline/engine_reference.json').read_text())
  t=time.monotonic()
  llm=LLM(model=str(R/'model'),tokenizer=str(R/'payload/final_study_20261120/data/processor'),dtype='bfloat16',enable_lora=True,lora_dtype=torch.float32,max_lora_rank=16,max_loras=1,max_model_len=4096,max_num_seqs=5,gpu_memory_utilization=.90,enforce_eager=True,enable_prefix_caching=False,limit_mm_per_prompt={'image':1},mm_processor_kwargs={'min_pixels':4096,'max_pixels':524288},trust_remote_code=False)
  req=LoRARequest('baseline',1,str(E/'adapters/baseline'))
  tok=llm.get_tokenizer();image=Image.open(ref['image']).convert('RGB');requests=[]
  for seq in ref['result']['candidate_tokens']:
   requests.append({'prompt':ref['rendered']+tok.decode(seq,skip_special_tokens=False),'multi_modal_data':{'image':image}})
  outputs=llm.generate(requests,SamplingParams(temperature=0,max_tokens=1,prompt_logprobs=1),lora_request=req,use_tqdm=False)
  values=[]
  for output,seq in zip(outputs,ref['result']['candidate_tokens']):
   expected=ref['input_ids']+seq
   assert output.prompt_token_ids==expected,'Native/vLLM prompt IDs differ'
   start=len(ref['input_ids']);values.append(sum(output.prompt_logprobs[start+k][token].logprob for k,token in enumerate(seq)))
  error=max(abs(a-b) for a,b in zip(values,ref['result']['sum_logprobs']))
  result={'seconds_including_load':time.monotonic()-t,'max_score_error':error,'tolerance':.001,'scores':values,'numerical_probe_passed':error<=.001,'full_acceptance':False,'pending':['all304weights coverage','pixel/grid identity','all prompt types both adapters','batch and permutation prediction parity','throughput']}
  (O/'result.json').write_text(json.dumps(result,indent=2))
 except BaseException as e:
  (O/'FAILED.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()},indent=2));raise

if __name__=='__main__':
 main()
