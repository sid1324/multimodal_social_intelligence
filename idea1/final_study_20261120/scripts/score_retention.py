"""Strict retention scoring; targets never enter the inference input dictionary."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft/src'))
from grounded_norm_sft.metrics.normlens import per_example, classification_report
MANIFEST=ROOT/'data/retention_inputs_v1.jsonl'
MANIFEST_SHA='71508a2521cefbeb61624866dfa116e725b5dc5640321fab4951eb47ac14cfe3'


def score(predictions):
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest()!=MANIFEST_SHA:
        raise ValueError('Frozen retention cohort changed')
    gold=[json.loads(s) for s in MANIFEST.read_text().splitlines()]
    expected={(r['task'],r['id']) for r in gold}
    found={}
    for r in predictions:
        key=(r['task'],r['id'])
        if key not in expected or key in found:raise ValueError('Duplicate or unexpected retention prediction')
        found[key]=r
    if set(found)!=expected:raise ValueError('Incomplete retention cohort')
    tasks={t:[] for t in ('normbank','normlens')}
    for r in gold:
        q=np.asarray(r['target'],dtype=float)
        modes=np.flatnonzero(q==q.max())
        label={'vote_probs':q,'unique_mode':int(modes[0]) if len(modes)==1 else None}
        row=found[r['task'],r['id']]
        native={'example_id':r['id'],'full_logprobs':row['full_logprobs']}
        tasks[r['task']].append(per_example(native,label))
    result={'manifest_sha256':MANIFEST_SHA,'scope':'secondary final-model retention; not stage-specific forgetting', 'tasks':{}}
    for task,rows in tasks.items():
        hard=[r for r in rows if r['gold'] is not None]
        classification=classification_report([r['gold'] for r in hard],[r['pred'] for r in hard],(0,1,2))
        result['tasks'][task]={'n':len(rows),'n_hard':len(hard),'n_tied_omitted':len(rows)-len(hard),
            'conditional_vote_nll':float(np.mean([r['cond_nll'] for r in rows])),
            'full_vocabulary_vote_nll':float(np.mean([r['full_nll'] for r in rows])),
            'valid_answer_mass':float(np.mean([r['valid_mass'] for r in rows])),
            'brier':float(np.mean([r['brier'] for r in rows])),
            'accuracy':classification['accuracy'],'macro_f1':classification['macro_f1'],'per_item':rows}
    assert result['tasks']['normbank']['n']==2000 and result['tasks']['normlens']['n']==291
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('predictions',type=Path);ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args();result=score([json.loads(s) for s in args.predictions.read_text().splitlines()])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
