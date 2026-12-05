"""Reproduce corrected seed-17 results using the original frozen scorer."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.metrics.normlens import score_model, contrast

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

label_path = PROJECT / 'private/prepare_normlens_v1/normlens_examples.jsonl'
assert hashlib.sha256(label_path.read_bytes()).hexdigest() == '2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f'
labels = {r['example_id']:r for r in read_jsonl(label_path) if r['split']=='test'}
assert len(labels) == 291
inventory = json.loads((ROOT / 'audit/prediction_inventory.json').read_text())
patterns = {'B1':'psc_b1_test_image_49665696/', 'H-T':'psc_corrected_primary_20261025/runs/hybrid_eval/eta050_ht_',
            'H-R':'psc_corrected_primary_20261025/runs/hybrid_eval/eta050_hr_'}
rows, provenance = {}, {}
for arm, pattern in patterns.items():
    matches = [ROOT.parent / r['path'] for r in inventory if pattern in r['path']]
    assert len(matches) == 1, matches
    path = matches[0]
    rows[arm] = read_jsonl(path)
    assert {r['arm'] for r in rows[arm]} == {arm}
    provenance[arm] = {'path':str(path.relative_to(ROOT.parent)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
ids = sorted(labels)
report = {'status':'Historical single-seed pilot; not a completed three-seed confirmation.',
          'provenance':provenance, 'scores':{arm:score_model(values,labels,ids) for arm,values in rows.items()},
          'contrasts':{f'H-T minus {arm}':contrast(rows['H-T'],rows[arm],labels,ids) for arm in ('B1','H-R')}}
(ROOT/'audit/historical_rescore.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'scores':{arm:value['seed_mean'] for arm,value in report['scores'].items()},
                  'contrasts':report['contrasts']},indent=2))
