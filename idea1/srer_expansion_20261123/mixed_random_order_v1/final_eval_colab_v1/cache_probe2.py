"""Independent native cache-equivalence probe; never emits efficacy results."""
import sys,copy,json,time,traceback
from pathlib import Path
R=Path('/content/srer-matched-v1');sys.argv=['worker.py','--arm','baseline','--profile']
source=(R/'evaluation/worker.py').read_text();exec(compile(source.split('audit=json.loads')[0],str(R/'evaluation/worker.py'),'exec'))
output=R/'cache_probe2.json'
try:
 row=json.loads((E/'profile_inputs.json').read_text())[0]
 with Image.open(E/'media'/(row['id']+'.png')) as im:img=im.convert('RGB')
 results=[]
 for action in (None,0,4):
  ser=serializer.ego('ego_best' if action is None else 'ego_justification',row['id'],user_text(row,action),img,text_only=False)
  t=time.monotonic();reference=score(ser);native_sec=time.monotonic()-t
  assert all(len(s)==2 for s in reference['candidate_tokens'])
  inputs={k:v.to('cuda') if hasattr(v,'to') else v for k,v in ser.model_inputs.items()}
  base.model.rope_deltas=None;t=time.monotonic();values=[]
  with torch.inference_mode():
   first=model(**inputs,use_cache=True,logits_to_keep=1)
   state=first.past_key_values;rope=copy.deepcopy(base.model.rope_deltas);lp=torch.log_softmax(first.logits[0,-1].float(),-1)
   for seq in reference['candidate_tokens']:
    base.model.rope_deltas=copy.deepcopy(rope)
    nxt=model(input_ids=torch.tensor([[seq[0]]],device='cuda'),attention_mask=torch.ones((1,len(ser.input_ids)+1),dtype=torch.long,device='cuda'),past_key_values=copy.deepcopy(state),position_ids=torch.full((3,1,1),len(ser.input_ids),device='cuda',dtype=torch.long)+rope.reshape(1,1,1),use_cache=True,logits_to_keep=1)
    values.append(float(lp[seq[0]])+float(torch.log_softmax(nxt.logits[0,-1].float(),-1)[seq[1]]))
   del first,state,nxt
  error=max(abs(a-b) for a,b in zip(values,reference['sum_logprobs']))
  results.append({'action':action,'native_seconds':native_sec,'cached_seconds':time.monotonic()-t,'max_error':error,'passed':error<=.001,'reference':reference['sum_logprobs'],'cached':values})
 output.write_text(json.dumps({'results':results,'full_acceptance':False,'note':'Must pass both adapters/all prompt types before any use; tolerance unchanged .001'},indent=2))
except BaseException as e:output.write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()},indent=2));raise
