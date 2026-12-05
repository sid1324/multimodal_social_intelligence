"""Only admit all four completed matched arms; development-only conclusions."""
from pathlib import Path
import hashlib,json,math,random,sys
from collections import defaultdict
P=Path(__file__).resolve().parent;R=P/'results';D=P/'payload'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
sys.path.insert(0,str(P.parent/'scripts'));from transfer_statistics import percentile
protocol=json.loads((D/'protocol.json').read_text());arms=protocol['arms'];summary=json.loads((R/'summary.json').read_text());ident=json.loads((R/'identity.json').read_text())
assert summary['status']=='complete' and summary['arms']==arms and summary['updates_per_arm']==64
assert (R/'COMPLETE').read_text().strip()==sha(R/'summary.json') and ident['protocol_sha256']==sha(D/'protocol.json')
assert ident['manifest_sha256']==sha(D/'manifest.json')
gold={r['id']:r for r in map(json.loads,(P/'gold_LOCAL_ONLY.jsonl').read_text().splitlines())};assert len(gold)==64
preds={};metrics={}
for arm in ['INITIAL']+arms:
 records=json.loads((R/(arm+'_dev.json')).read_text());assert len(records)==64 and {r['id'] for r in records}==set(gold)
 preds[arm]={r['id']:r for r in records};metrics[arm]={}
 if arm!='INITIAL':
  done=json.loads((R/arm/'COMPLETE.json').read_text());assert done['updates']==64 and done['initial_sha256']==summary['initial_adapter_sha256'] and done['final_sha256']!=done['initial_sha256']
  assert done['dev_sha256']==sha(R/(arm+'_dev.json')) and done['train_log_sha256']==sha(R/arm/'train_log.json')
  assert json.loads((R/arm/'initial.json').read_text())['schedule_sha256']==sha(R/'schedule.json')
  logs=json.loads((R/arm/'train_log.json').read_text());assert len(logs)==64 and [x['update'] for x in logs]==list(range(1,65))
  schedule=json.loads((R/'schedule.json').read_text());assert [o['id'] for u in logs for o in u['observations']]==[e['id'] for e in schedule]
 for key,r in preds[arm].items():
  q=gold[key]['vote_probs'];lp=r['log_probs'];assert r['group_id']==gold[key]['group_id'] and len(lp)==2 and all(math.isfinite(x) for x in lp) and abs(sum(math.exp(x) for x in lp)-1)<1e-5
  assert r['prompt_sha256']==preds['INITIAL'][key]['prompt_sha256'] and r['sheet_sha256']==preds['INITIAL'][key]['sheet_sha256']
  metrics[arm][key]={'nll':-sum(a*b for a,b in zip(q,lp)),'vote_credit':q[max(range(2),key=lambda j:lp[j])]}
means={arm:{metric:sum(x[metric] for x in values.values())/64 for metric in ['nll','vote_credit']} for arm,values in metrics.items()}
contrasts={}
for a,b in protocol['contrasts']:
 groups=defaultdict(list)
 for key in gold:groups[gold[key]['group_id']].append(metrics[a][key]['nll']-metrics[b][key]['nll'])
 values=[(sum(x),len(x)) for k,x in sorted(groups.items())];rng=random.Random(20261126);draws=[]
 for _ in range(20000):
  sampled=rng.choices(values,k=len(values));draws.append(sum(s for s,n in sampled)/sum(n for s,n in sampled))
 draws.sort();contrasts[a+' minus '+b]={'nll_difference':means[a]['nll']-means[b]['nll'],'exploratory_family_adjusted_ci99':[percentile(draws,.005),percentile(draws,.995)]}
out={'scope':'Exploratory VideoNorms domain-adaptation pilot; exposed development data, one seed, not publication confirmation','n':64,'groups':len(groups),'means':means,'contrasts':contrasts,'all_four_arms_complete':True,'protocol_sha256':sha(D/'protocol.json')}
(P/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
