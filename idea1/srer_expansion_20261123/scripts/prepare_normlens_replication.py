"""Freeze the exposed historical test without placing gold in inference inputs."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];S=ROOT/'srer_expansion_20261123';R=ROOT/'multimodal_social_intelligence/grounded_norm_sft';OUT=S/'replication_normlens_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
 p=OUT/name;content=json.dumps(obj,indent=2,sort_keys=True)+'\n'
 if p.exists() and p.read_text()!=content:raise ValueError('Frozen artifact changed: '+name)
 p.write_text(content)
labels=[json.loads(x) for x in (R/'private/prepare_normlens_v1/normlens_examples.jsonl').read_text().splitlines()];labels=sorted([r for r in labels if r['split']=='test'],key=lambda r:r['example_id']);assert len(labels)==291 and len({r['group_id'] for r in labels})==253
pred={}
for arm,fn in [('B1','psc_b1_conditions_test_v1.json'),('H-T','psc_ht_corrected_primary_scored_v1.json'),('H-R','psc_hr_corrected_primary_scored_v1.json')]:
 ref=json.loads((R/'provenance'/fn).read_text())['inputs']['image']['predictions'];p=Path(ref['path']);assert sha(p)==ref['sha256'];pred[arm]={r['example_id']:r for r in map(json.loads,p.read_text().splitlines())};assert set(pred[arm])=={r['example_id'] for r in labels}
inputs=[]
for r in labels:
 ser=pred['B1'][r['example_id']]['serializer'];keys=['prompt_sha256','num_tokens','num_visual_tokens','answer_token_ids']
 for arm in pred:assert {k:pred[arm][r['example_id']]['serializer'][k] for k in keys}=={k:ser[k] for k in keys}
 path=ROOT/'final_study_20261120/data/normlens_images'/r['image'];assert sha(path) in r['image_file_sha256s']
 inputs.append({'id':r['example_id'],'action':r['action'],'image_path':str(path.relative_to(ROOT)),'image_sha256':sha(path),'rgb_sha256':r['rgb_sha256'],'reference':{k:ser[k] for k in keys}})
save('inputs.json',inputs);save('gold.json',labels)
save('protocol.json',{'status':'prepared_not_executed','purpose':'exposed historical test replication, not new independent confirmation','n':291,'source_groups':253,'arms':['B1','H-T','H-R'],'training':'existing selected AWS seed17 exports; no retraining or reselection','endpoint':'conditional vote NLL over all291, original 3-class vote probabilities','contrasts':['H-T minus B1','H-T minus H-R'],'family_size':2,'bootstrap_replicates':20000,'bootstrap_seed':20261124,'ci_two_sided':.975,'favorable_direction':'negative','inference':'same accepted native L40S runtime for all arms; original image budget, no intervention hooks, BF16base/FP32LoRA','inputs_sha256':sha(OUT/'inputs.json'),'gold_sha256':sha(OUT/'gold.json'),'execution':'separate follow-up; old evaluation deadline and completed results remain unchanged','interpretation':'Both adjusted upper bounds below zero support directional exposed-test replication; otherwise retain uncertainty and report all results.'})
print('Frozen291 examples,253groups; all3 historical prompt references agree; all image file hashes verified.')
