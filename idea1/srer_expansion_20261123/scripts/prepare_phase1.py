"""Prepare outcome-independent candidate cohorts and verify historical evidence.

This does not authorize inference: media, prompt and runtime acceptance remain gates.
"""
import hashlib
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
OLD = WORKSPACE / 'final_study_20261120'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main():
    sources = {}
    video = []
    for split in ('train', 'dev', 'test'):
        path = OLD / f'data/prepared/benchmark_{split}.jsonl'
        sources[str(path.relative_to(WORKSPACE))] = sha(path)
        for row in map(json.loads, path.read_text().splitlines()):
            video.append({'id': row['id'], 'group_id': row['group_id'],
                          'language': row['input']['language'],
                          'video_file': row['video_file'], 'prior_h1_split': split})
    assert len(video) == len({r['id'] for r in video}) == 542
    assert len({r['group_id'] for r in video}) == 32
    ego_path = WORKSPACE / 'analysis1_verified/data/egonormia/final_data.json'
    sources[str(ego_path.relative_to(WORKSPACE))] = sha(ego_path)
    ego = []
    for item_id, row in json.loads(ego_path.read_text()).items():
        assert row['id'] == item_id
        group = item_id.split('_', 1)[0]
        assert str(uuid.UUID(group)) == group
        ego.append({'id': item_id, 'group_id': group})
    assert len(ego) == len({r['id'] for r in ego}) == 1853
    assert len({r['group_id'] for r in ego}) == 1075
    cohorts = {}
    for name, rows in [('videonorms', video), ('egonormia', ego)]:
        path = ROOT / f'data/{name}_candidate_cohort.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n'
                                for r in sorted(rows, key=lambda r: r['id'])))
        sizes = Counter(r['group_id'] for r in rows)
        cohorts[name] = {'items': len(rows), 'groups': len(sizes),
                         'min_group_size': min(sizes.values()),
                         'max_group_size': max(sizes.values()),
                         'sha256': sha(path), 'path': str(path.relative_to(ROOT))}
    historical = json.loads((OLD / 'audit/historical_rescore.json').read_text())
    verified = {}
    for arm, record in historical['provenance'].items():
        path = WORKSPACE / record['path']
        assert sha(path) == record['sha256'], arm
        verified[arm] = {**record, 'sha256_verified': True,
                         'rows': len(path.read_text().splitlines())}
    write_json(ROOT / 'audit/cohort_preparation.json', {
        'checked_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'candidate_cohorts_prepared_not_inference_ready',
        'cohorts': cohorts, 'source_hashes': sources,
        'historical_predictions': verified,
        'model_outcomes_used_for_cohort_selection': False,
        'inference_gates': ['media availability and decoding',
                            'SRER training overlap audit',
                            'prompt and scoring acceptance',
                            'checkpoint identity and matched runtime',
                            'budget measurement and final cohort lock'],
        'group_limitations': {
            'videonorms': 'Existing connected source-component map; shared shows may create additional dependence.',
            'egonormia': 'UUID-prefix convention supported by author code; original metadata join and 1077-versus-1075 discrepancy unresolved.'},
        'exposure': 'Previously exposed benchmarks; neither cohort is claimed untouched.'})
    print(json.dumps(cohorts, indent=2))


if __name__ == '__main__':
    main()
