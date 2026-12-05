"""Post-hoc seed17 diagnostics; never replace the frozen primary contrast."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.metrics.normlens import per_seed_values
from grounded_norm_sft.metrics.bootstrap import cluster_bootstrap

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

labels_path = PROJECT / 'private/prepare_normlens_v1/normlens_examples.jsonl'
assert hashlib.sha256(labels_path.read_bytes()).hexdigest() == '2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f'
labels = {r['example_id']: r for r in read(labels_path) if r['split'] == 'test'}
ids = sorted(labels)
source = json.loads((ROOT / 'audit/historical_rescore.json').read_text())
per = {}
for arm, rec in source['provenance'].items():
    path = ROOT.parent / rec['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == rec['sha256']
    values = per_seed_values(read(path), labels, ids)
    assert set(values) == {17}
    per[arm] = values[17]

result = {'status': 'Post-hoc, single-seed exploratory diagnostics; no multiplicity-adjusted claims',
          'provenance': source['provenance'], 'comparisons': {}}
for control in ('B1', 'H-R'):
    out = {}
    for name, subset in [('all', ids),
                         ('untied', [i for i in ids if labels[i]['unique_mode'] is not None]),
                         ('wrong_okay', [i for i in ids if labels[i]['unique_mode'] in (0, 1)]),
                         ('impossible', [i for i in ids if labels[i]['unique_mode'] == 2])]:
        groups = [labels[i]['group_id'] for i in subset]
        nll = np.array([per['H-T'][i]['cond_nll'] - per[control][i]['cond_nll'] for i in subset])
        entry = {'n': len(subset), 'nll_difference': cluster_bootstrap(nll, groups)}
        if name != 'all':
            accuracy = [int(per['H-T'][i]['pred'] == labels[i]['unique_mode']) -
                        int(per[control][i]['pred'] == labels[i]['unique_mode']) for i in subset]
            entry['accuracy_difference'] = cluster_bootstrap(accuracy, groups)
        if name == 'all':
            group_ids = sorted(set(groups))
            leave_one = [float(nll[np.array(groups) != g].mean()) for g in group_ids]
            entry['leave_one_image_group_out'] = {
                'min_difference': min(leave_one), 'max_difference': max(leave_one),
                'n_nonnegative': sum(v >= 0 for v in leave_one), 'n_groups': len(group_ids),
                'interpretation': 'Point-estimate influence only; not independent replication.'}
            entry['example_nll_improved'] = int((nll < 0).sum())
            entry['example_nll_worsened'] = int((nll > 0).sum())
        out[name] = entry
    result['comparisons'][control] = out
(ROOT / 'audit/historical_sensitivity.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result['comparisons'], indent=2))
