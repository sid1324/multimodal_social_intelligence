"""Matched clean curriculum/mixture schedules; no training occurs here."""
import hashlib
import json
import math
from collections import Counter, deque
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
OUT=ROOT/'data/schedules'
OUT.mkdir(exist_ok=True)

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]
def seed_for(tag,seed):
    return int.from_bytes(hashlib.sha256(f'h1_v1|{tag}|{seed}'.encode()).digest()[:8],'big')
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True))

nl_path=PROJECT/'private/prepare_normlens_v1/normlens_examples.jsonl'
nb_path=PROJECT/'private/prepare_normbank_v1/normbank_examples.jsonl'
vn_path=ROOT/'data/prepared/full_train.jsonl'
nl=sorted(r['example_id'] for r in read(nl_path) if r['split']=='train')
nb_rows=[r for r in read(nb_path) if r['split']=='train']
nb_key='example_id' if 'example_id' in nb_rows[0] else 'id'
nb=sorted((r[nb_key] for r in nb_rows),key=lambda s:hashlib.sha256(('h1_nb_selection_v1|'+s).encode()).digest())[:1395]
vn=sorted(r['id'] for r in read(vn_path))
assert len(nl)==1395 and len(nb)==1395 and len(set(nb))==1395
streams={'normbank':nb,'normlens':nl,'videonorms':vn}
write(OUT/'source_ids.json',streams)
receipts=[]
for seed in (17,29,43):
    units={}
    for task,ids in streams.items():
        units[task]=[]
        for epoch in range(3):
            ordered=list(ids)
            random.Random(seed_for(f'{task}|epoch{epoch}',seed)).shuffle(ordered)
            for index in range(0,len(ordered),16):
                units[task].append({'task':task,'epoch':epoch,'ids':ordered[index:index+16],
                                    'loss_denominator':16,'source_weight':1.0})
    curriculum=[unit for task in streams for unit in units[task]]
    queues={task:deque(values) for task,values in units.items()}
    rng=random.Random(seed_for('mixture_interleave',seed)); mixture=[]
    while any(queues.values()):
        active=[task for task,queue in queues.items() if queue]
        task=rng.choices(active,weights=[len(queues[t]) for t in active])[0]
        mixture.append(queues[task].popleft())
    # Paired schedule contract: identical source-internal sequence and exact
    # examples, weights, batch boundaries and partial-batch normalization.
    assert len(curriculum)==len(mixture)
    for task in streams:
        assert [u for u in curriculum if u['task']==task]==[u for u in mixture if u['task']==task]
        count=Counter(i for u in units[task] for i in u['ids'])
        assert count==Counter({i:3 for i in streams[task]})
    for arm,schedule in (('curriculum',curriculum),('mixture',mixture)):
        obj={'schema':'h1_clean_schedule_v1','status':'prepared_not_launch_sealed','arm':arm,'seed':seed,
             'learning_rate':1e-4,'lr_policy':'constant_from_first_step_no_warmup',
             'gradient_clip':1.0,'optimizer_reset_at_source_boundary':False,
             'loss':'sum of full-vocabulary soft-label CE per example divided by 16; all source weights 1',
             'steps':len(schedule),'examples':sum(len(u['ids']) for u in schedule),'units':schedule}
        path=OUT/f'{arm}_seed{seed}.json'; write(path,obj)
        receipts.append({'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'steps':obj['steps'],'examples':obj['examples']})
write(ROOT/'audit/schedule_identity.json',{'checks':'passed for all three seed pairs',
      'source_counts':{k:len(v) for k,v in streams.items()},'schedules':receipts,
      'input_hashes':{str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (nl_path,nb_path,vn_path)}})
print(json.dumps({'source_counts':{k:len(v) for k,v in streams.items()},'steps_per_run':len(curriculum),
                  'paired_seeds_verified':[17,29,43]}))
