import json,hashlib,re,math,shutil,collections,heapq,datetime
from pathlib import Path
F=Path(__file__).resolve().parent;R=F.parent;P=F/'payload';P.mkdir(exist_ok=True);old=R.parent/'completion_control_v1/payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
ids=json.loads((R/'screen_plan.json').read_text())['cohorts']['A'][:32]
rows={r['id']:r for r in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())}
source=R.parents[1]/'multimodal_social_intelligence/grounded_norm_sft/private/prepare_normbank_v1/normbank_examples.jsonl';source=source.resolve()
stop=set('a an the is are was were to of for in on at and or with by from it this that their they them person other s'.split())
def tok(s):return [w for w in re.findall(r'[a-z]+',s.lower()) if w not in stop and len(w)>1]
docs=[];df=collections.Counter()
for line in source.open():
 d=json.loads(line)
 if d['split']!='train' or d.get('conflicting_labels'):continue
 text=d['setting']+' '+d['behavior']+' '+d['constraints'];ts=tok(text)
 if not ts:continue
 docs.append((d,collections.Counter(ts),len(ts)));df.update(set(ts))
N=len(docs);avg=sum(n for _,_,n in docs)/N
selected=[]
for i in ids:
 r=rows[i].copy();q=set(tok(' '.join(r['behaviors'])));rank=[]
 for d,counts,n in docs:
  score=sum(math.log(1+(N-df[t]+.5)/(df[t]+.5))*counts[t]*2.2/(counts[t]+1.2*(.25+.75*n/avg)) for t in q if counts[t])
  if score>0:rank.append((score,d['example_id'],d))
 best=sorted(rank,key=lambda x:(-x[0],x[1]))[:3];assert len(best)==3
 r['retrieved_examples']=[{'id':d['example_id'],'split':d['split'],'score':score,'setting':d['setting'],'behavior':d['behavior'],'constraints':d['constraints'],'judgment':['taboo','normal','expected'][max(range(3),key=lambda k:d['label_probs'][k])]} for score,_,d in best]
 selected.append(r);src=old/'media'/r['sheet_path'];assert sha(src)==r['sheet_sha256'];dst=P/'media'/r['sheet_path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
(P/'inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
freeze={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'ids':ids,'split':'32 fixed Screen-A items only; no B tuning','arms':['B1'],'conditions':['clean','describe','retrieve'],'T7':'generate scene description from image without action/justification options, max80tokens; then score with original image plus description','T8':'training-only NormBank BM25 top3, query all action options equally; lexical retrieval baseline, NOT proposed embedding retrieval or exact NormThinker replication','scoring':'unchanged five candidate scores and all action-conditioned justification scores; report sequential and joint separately','hypotheses':'exploratory; no significance claims or modification of frozen full-B method','training_index_sha256':sha(source),'training_index_rows':N,'prompt_limits':'truncate each retrieved constraint to300characters, each setting/behavior to120characters, append all3 regardless of outcome','no_ego_labels_uploaded':True,'description_cap_hits':'retain and report, no outcome-based exclusion','budget_reservation_usd':1.1}
save(F/'freeze.json',freeze)
prot=json.loads((R/'full_stage/payload/protocol.json').read_text());prot.update(stage='prompt_tests_v1',ids=ids,arms=['B1'],conditions=freeze['conditions'],freeze_sha256=sha(F/'freeze.json'));save(P/'protocol.json',prot)
c=json.loads((R/'payload/B1.json').read_text());c['output']='/data/srer_prompt_tests_v1/outputs/B1';save(P/'B1.json',c)
bridge={}
for p in (R/'full_stage/download/outputs/B1').glob('*.json'):
 d=json.loads(p.read_text())
 if d.get('condition')=='clean' and d.get('id') in ids:bridge[d['id']]=d
assert len(bridge)==32;save(P/'references.json',bridge)
receipt=json.loads((R.parent/'completion_control_v1/pipeline_receipt.json').read_text());assert receipt['status']=='complete'
complete=json.loads((R.parent/'completion_control_v1/COMPLETE.json').read_text());assert complete['modal_app_state']=='stopped' and complete['recovery_launched']==False
save(F/'budget.json',{'previous_total_reserved':99.8,'release_completed_completion_control':.9,'retained_completion_bound':5.1,'completion_gpu_resource_estimate':receipt['seconds']*(.000542+4*.0000131+48*.00000222),'new_bound':1.1,'gpu_seconds_max':1200,'max_calls':1,'automatic_retries':0,'overall_reserved_after':100.,'modal_reserved_after':40.,'caps':{'overall':100,'modal':50},'actual_invoice_known':False})
print('Prepared',len(selected),'cases; indexed',N,'training-only NormBank rows')
