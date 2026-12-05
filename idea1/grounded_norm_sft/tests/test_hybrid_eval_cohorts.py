"""The same sealed test IDs/controls apply to each actual hybrid arm."""
from pathlib import Path
from copy import deepcopy
import json
import pytest
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import write_once_json,write_once_jsonl
from grounded_norm_sft.interventions.evaluation import evaluation_cohort,validate_scoring_seal
from grounded_norm_sft.data.eval_manifests import shuffle_maps
from grounded_norm_sft.data.normbank import retention_subset
ROOT=Path(__file__).resolve().parents[1]


def launch(condition='image',task='normlens'):
    paths={t:ROOT/f'private/prepare_{t}_v1/{t}_examples.jsonl' for t in ('normlens','normbank')}
    mapping=ROOT/'private/eval_manifests_preseal_v1/shuffle_map_test.json'
    return dict(eval=dict(task=task,condition=condition,split='test',shuffle_map=str(mapping),shuffle_map_sha256=sha256_file(mapping)),data={k:v for t,p in paths.items() for k,v in [(t+'_manifest',str(p)),(t+'_manifest_sha256',sha256_file(p))]})


@pytest.mark.parametrize('condition',['image','text_only','shuffle'])
def test_real_fixed_normlens291_inputs_and_frozen_shuffle(condition):
    l=launch(condition);records,task,actual,letters,mapping=evaluation_cohort(l)
    source=[json.loads(x) for x in Path(l['data']['normlens_manifest']).read_text().splitlines()]
    assert len(records)==291 and [r['example_id'] for r in records]==sorted(r['example_id'] for r in source if r['split']=='test')
    assert actual==condition and letters==('A','B','C')
    assert all('votes' not in r and 'label_probs' not in r for r in records)
    assert mapping==(shuffle_maps(source)['test']['mapping'] if condition=='shuffle' else None)


def test_real_fixed_normbank2000_inputs():
    l=launch('normbank_retention','normbank_retention');records,task,condition,letters,mapping=evaluation_cohort(l)
    source=[json.loads(x) for x in Path(l['data']['normbank_manifest']).read_text().splitlines()]
    assert len(records)==2000 and [r['example_id'] for r in records]==retention_subset(source)
    assert task=='normbank' and letters==('D','E','F') and mapping is None


def test_wrong_cohort_shuffle_and_scoring_seal_fail_closed(tmp_path):
    l=launch('shuffle');mapping=json.loads(Path(l['eval']['shuffle_map']).read_text());key=next(iter(mapping));mapping[key]['image']='wrong.jpg';p=tmp_path/'shuffle.json';write_once_json(p,mapping)
    l['eval'].update(shuffle_map=str(p),shuffle_map_sha256=sha256_file(p))
    with pytest.raises(ValueError,match='shuffle map mismatch'):evaluation_cohort(l)
    l=launch();source=[json.loads(x) for x in Path(l['data']['normlens_manifest']).read_text().splitlines()];source.remove(next(r for r in source if r['split']=='test'));p=tmp_path/'short.jsonl';write_once_jsonl(p,source);l['data'].update(normlens_manifest=str(p),normlens_manifest_sha256=sha256_file(p))
    with pytest.raises(ValueError,match='291'):evaluation_cohort(l)
    seal=ROOT/'provenance/SEAL_A_BASELINE_SCORING_20261023.txt'
    assert validate_scoring_seal(dict(scoring_seal=dict(path=str(seal),sha256=sha256_file(seal))))==sha256_file(seal)
    with pytest.raises(ValueError,match='scoring seal'):validate_scoring_seal(dict(scoring_seal=dict(path=str(seal),sha256='0'*64)))
