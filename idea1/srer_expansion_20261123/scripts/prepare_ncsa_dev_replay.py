import json,tarfile,hashlib
from pathlib import Path
S=Path(__file__).resolve().parents[1];WORK=S.parent;R=WORK/'multimodal_social_intelligence/grounded_norm_sft';OUT=S/'development_replay_v1';OUT.mkdir(exist_ok=True);REMOTE='/scratch/bjuv/ssingh40/mml_final_20261120';ST=REMOTE+'/srer_expansion_20261123'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
labels={r['example_id']:r for r in map(json.loads,(R/'private/prepare_normlens_v1/normlens_examples.jsonl').read_text().splitlines()) if r['split']=='dev'};ids=sorted(labels)[:4]
p=next((R/'provenance/psc_b1_complete_49659163').rglob('dev_epoch2/predictions.jsonl'));refs={r['example_id']:r['serializer'] for r in map(json.loads,p.read_text().splitlines())}
archives={'B1':'20261124T0650Z/B1_training.tar.gz','H-T':'20261124T0835Z/HT_training_export.tar.gz','H-R':'20261124T1020Z/HR_training_export.tar.gz'}
all_expected={}
for arm,arc in archives.items():
 expected={}
 with tarfile.open(S/'audit/aws_snapshots'/arc,'r|gz') as t:
  for m in t:
   if not m.isfile():continue
   if arm=='B1' and m.name.endswith('/matched/B1/dev_epoch2/predictions.jsonl'):
    expected={r['example_id']:r['full_logprobs'] for r in map(json.loads,t.extractfile(m).read().decode().splitlines())}
   elif arm!='B1' and '/matched/'+arm+'/dev/u00261/clean-' in m.name and m.name.endswith('.json'):
    r=json.load(t.extractfile(m))
    if 'answer' in r and 'example_id' in r:expected[r['example_id']]=r['answer']['native_answer_log_probabilities']
 all_expected[arm]=expected
ids=sorted(set(labels).intersection(*(set(x) for x in all_expected.values())))
if len(ids)!=296:raise ValueError('Insufficient common development references')
for arm,expected in all_expected.items():
 rows=[]
 for i in ids:
  g=labels[i];image=WORK/'final_study_20261120/data/normlens_images'/g['image'];assert sha(image) in g['image_file_sha256s']
  rows.append({'id':i,'action':g['action'],'image_path':str(image.relative_to(WORK)),'image_sha256':sha(image),'rgb_sha256':g['rgb_sha256'],'reference':{k:refs[i][k] for k in ['prompt_sha256','num_tokens','num_visual_tokens','answer_token_ids']},'reference_full_logprobs':expected[i]})
 p=OUT/(arm+'_preflight_inputs.json');p.write_text(json.dumps(rows,indent=2)+'\n')
 c=json.loads((S/'replication_normlens_v1'/(arm+'_aws.json')).read_text());oldroot='/home/ubuntu/srer-study'
 for k in ['model_dir','processor_dir','training_run','adapter_dir']:c[k]=c[k].replace(oldroot,REMOTE)
 c.update(code_root=ST+'/replication_normlens_v1/accepted_port',acceptance_summary=ST+'/runs/native_acceptance_a10040_24439997/summary.json',acceptance_sha256=sha(S/'replication_normlens_v1/ncsa_acceptance_summary.json'),inputs=ST+'/development_replay_v1/'+p.name,inputs_sha256=sha(p),output=ST+'/runs/normlens_ncsa_dev_replay_v1/'+arm,max_seconds=900,mode='development_replay',validation_module_sha256=sha(S/'scripts/replication_validation.py'))
 (OUT/(arm+'_ncsa_preflight.json')).write_text(json.dumps(c,indent=2)+'\n')
print('All3 selected-epoch development references prepared for296fixed IDs; no gold passed to GPU.')
