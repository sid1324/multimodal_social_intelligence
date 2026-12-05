"""Fixed development-only pilot cohorts, independent of model outcomes."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json
P=Path(__file__).resolve().parent;W=P.parents[1];D=W/'final_study_20261120/data/prepared'
read=lambda p:[json.loads(l) for l in p.read_text().splitlines()]
h=lambda x:hashlib.sha256(x.encode()).hexdigest()
def select(rows,n,salt):
 groups=defaultdict(list)
 for r in sorted(rows,key=lambda r:h(salt+r['id'])):groups[r['group_id']].append(r)
 out=[]
 while len(out)<n:
  progress=False
  for g in sorted(groups,key=h):
   if groups[g] and len(out)<n:out.append(groups[g].pop(0));progress=True
  if not progress:raise ValueError('Insufficient fixed candidate pool')
 return out
train=select(read(D/'full_train.jsonl'),128,'pilot-train-v1:')
review_ids={r['id'] for r in read(P/'E1_review_packet.jsonl')}
for r in read(P/'E2_pair_review_packet.jsonl'):review_ids.update(q['id'] for q in r['questions'])
dev=select([r for r in read(D/'full_dev.jsonl') if r['id'] not in review_ids],64,'pilot-dev-v1:')
assert not {r['group_id'] for r in train}&{r['group_id'] for r in dev}
assert not {r['video_file'] for r in train}&{r['video_file'] for r in dev}
supervision={r['id']:r for r in read(P.parent/'evidence_selector_v1/training_evidence_supervision.jsonl')}
for r in train:assert r['id'] in supervision
for name,rs in [('pilot_train128.jsonl',train),('pilot_dev64.jsonl',dev),('pilot_train_evidence128.jsonl',[supervision[r['id']] for r in train])]:
 f=P/name
 if f.exists():raise ValueError('Refusing cohort overwrite')
 f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
report={'status':'Fixed data preparation only; no training launch; spatial masks still unreviewed','train_n':128,'dev_n':64,'train_groups':dict(Counter(r['group_id'] for r in train)),'dev_groups':dict(Counter(r['group_id'] for r in dev)),'train_dev_group_overlap':0,'dev_item_overlap_evidence_screens':0,'development_exposure':'Previously exposed development dataset, not fresh confirmation. Evidence screens share development source groups; not independent of development selection.','selection':'Stable hash round-robin groups before new outcomes, no class/score filtering','teacher_evidence':'Training-only official prose may reveal label. Must be absent from evaluation inputs and equalized across evidence-supervised comparison arms.','all_arms_same_initialization':True,'fixed_updates':64,'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('pilot_*.jsonl')}}
(P/'pilot_cohort_COMPLETE.json').write_text(json.dumps(report,indent=2)+'\n');print('Frozen128 training items across',len(report['train_groups']),'sources and64 dev items across',len(report['dev_groups']),'sources')
