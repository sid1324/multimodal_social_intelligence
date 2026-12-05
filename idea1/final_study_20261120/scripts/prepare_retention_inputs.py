"""Reuse original frozen NormBank retention IDs and all original NormLens test IDs."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0,str(PROJECT/'src'))
from grounded_norm_sft.data.normbank import retention_subset


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    historical=PROJECT/'provenance/psc_b0_retention_49659717/runs/b0_eval/eval_B0_normbank_retention_test_normbank_retention_1e85163c21d1990f/manifest.json'
    sources={s:PROJECT/f'private/prepare_{s}_v1/{s}_examples.jsonl' for s in ('normbank','normlens')}
    records={s:[json.loads(line) for line in path.read_text().splitlines()] for s,path in sources.items()}
    nb_ids=retention_subset(records['normbank'])
    assert nb_ids==json.loads(historical.read_text())['expected_ids']
    assert len(nb_ids)==len(set(nb_ids))==2000
    nl_rows=[r for r in records['normlens'] if r['split']=='test']
    assert len(nl_rows)==291 and len({r['group_id'] for r in nl_rows})==253
    rows=[]
    for task in ('normbank','normlens'):
        index={r['example_id']:r for r in records[task]}
        ids=nb_ids if task=='normbank' else sorted(r['example_id'] for r in nl_rows)
        for key in ids:
            r=index[key]
            assert r['split']=='test'
            if task=='normbank':
                inp={k:r[k] for k in ('example_id','setting','behavior','constraints')}
                target=r['label_probs'];image=None;group=None
            else:
                inp={k:r[k] for k in ('example_id','action')}
                target=r['vote_probs'];group=r['group_id']
                image=ROOT/'data/normlens_images'/r['image']
                assert sha(image) in r['image_file_sha256s']
                image={'path':str(image.relative_to(ROOT)),'sha256':sha(image)}
            rows.append({'task':task,'id':key,'input':inp,'image':image,'target':target,'group':group})
    out=ROOT/'data/retention_inputs_v1.jsonl'
    content=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
    if out.exists() and out.read_text()!=content:raise ValueError('Existing retention manifest differs')
    out.write_text(content)
    receipt={'status':'prepared_not_evaluated','rows':len(rows),'normbank_rows':2000,'normlens_rows':291,
             'normlens_groups':253,'normbank_ids_match_historical':True,'manifest_sha256':sha(out),
             'historical_manifest_sha256':sha(historical),'source_hashes':{s:sha(path) for s,path in sources.items()},
             'note':'Targets separate from input allowlists; no held-out model outputs used. NormBank groups not inferred.'}
    (ROOT/'audit/retention_inputs_v1.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
