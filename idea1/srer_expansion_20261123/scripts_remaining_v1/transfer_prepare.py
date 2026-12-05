"""CPU-only, outcome-independent SRER transfer inputs, gold and media audit."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
OLD = WORK / 'final_study_20261120'
PROJECT = WORK / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.schedules import build_training_schedule
from grounded_norm_sft.prompts import render_ego_sensible
from grounded_norm_sft.constants import EGO_SOURCE_SHA256


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write(name, records):
    path = ROOT / 'data' / name
    path.write_text(''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in records))
    return {'path': str(path.relative_to(WORK)), 'sha256': sha(path), 'count': len(records)}


def grams(text):
    words = re.findall(r'\w+', text.casefold())
    return {tuple(words[i:i+8]) for i in range(max(0, len(words)-7))}


def main():
    artifacts = {}
    frames = json.loads((OLD / 'audit/frame_manifest.json').read_text())
    native_reference_path=OLD/'audit/native_input_acceptance.json'
    native_reference=json.loads(native_reference_path.read_text())
    native_rows={r['id']:r for r in native_reference['records']
                 if r['manifest'].startswith('benchmark_') and r['condition']=='visual_text'}
    assert len(native_rows)==542 and not native_reference['failures']
    video = sorted([r for split in ('train', 'dev', 'test')
                    for r in rows(OLD / f'data/prepared/benchmark_{split}.jsonl')], key=lambda r: r['id'])
    assert len(video) == len({r['id'] for r in video}) == 542
    video_inputs, video_gold = [], []
    for row in video:
        frame, = [f for f in frames if f['clip_path'].endswith('/' + row['video_file'])]
        sheet = OLD / frame['sheet_path']
        assert sha(sheet) == frame['sheet_sha256']
        video_inputs.append({k: row[k] for k in ('id', 'group_id', 'input', 'specific_norm')} | {
            'sheet_path': str(sheet.relative_to(WORK)), 'sheet_sha256': frame['sheet_sha256'],
            'source_clip_sha256': frame['clip_sha256'],
            'native_reference': {k:native_rows[row['id']][k] for k in ('prompt_sha256','tokens','visual_tokens','answer_token_ids')}})
        assert row['label'] in (0, 1)
        video_gold.append({'id': row['id'], 'group_id': row['group_id'], 'label': row['label']})
    artifacts['videonorms_inputs'] = write('transfer_videonorms542_inputs.jsonl', video_inputs)
    artifacts['videonorms_gold'] = write('transfer_videonorms542_gold.jsonl', video_gold)

    ego_path = WORK / 'analysis1_verified/data/egonormia/final_data.json'
    assert sha(ego_path)==EGO_SOURCE_SHA256
    ego = json.loads(ego_path.read_text())
    assert len(ego) == 1853
    media = json.loads((OLD / 'audit/ego_media_manifest.json').read_text())
    verified = {}
    for row in media['entries']:
        assert row['id'] not in verified and row['status'] == 'verified'
        path = OLD / row['sheet_path']
        assert sha(path) == row['sheet_sha256']
        verified[row['id']] = row
    assert len(verified) == 400 and set(verified) <= set(ego)
    ego_inputs, ego_gold, missing = [], [], []
    for item_id, row in sorted(ego.items()):
        assert row['id'] == item_id
        group = item_id.split('_', 1)[0]
        inp = {'id': item_id, 'group_id': group, 'behaviors': row['behaviors'],
               'justifications': row['justifications'],
               'sensible_user_text_sha256': hashlib.sha256(render_ego_sensible(row['behaviors']).encode()).hexdigest()}
        if item_id in verified:
            m = verified[item_id]
            inp.update(sheet_path=str((OLD/m['sheet_path']).relative_to(WORK)),
                       sheet_sha256=m['sheet_sha256'], source_sha256=m['source_sha256'],
                       media_status='hash_verified_existing400', decode_protocol=m['protocol'])
        else:
            inp['media_status'] = 'no_verified_sheet_in_production_manifest'
            missing.append({'id': item_id, 'path': f'video/{item_id}/video_prev.mp4',
                            'lfs_sha256': None, 'lfs_size': None,
                            'requirement': 'Obtain pinned LFS metadata, verify download, decode pre-action frames, record provenance.'})
        ego_inputs.append(inp)
        assert len(row['behaviors']) == len(row['justifications']) == 5
        assert type(row['correct']) is int and 0 <= row['correct'] < 5
        assert all(type(i) is int and 0 <= i < 5 for i in row['sensibles'])
        ego_gold.append({'id': item_id, 'group_id': group,
                         'correct_idx': row['correct'], 'sensible_idx': row['sensibles']})
    artifacts['ego1853_inputs'] = write('transfer_ego1853_inputs.jsonl', ego_inputs)
    artifacts['ego1853_gold'] = write('transfer_ego1853_gold.jsonl', ego_gold)
    artifacts['ego400_inputs'] = write('transfer_ego400_inputs.jsonl', [r for r in ego_inputs if r['id'] in verified])
    artifacts['ego400_gold'] = write('transfer_ego400_gold.jsonl', [r for r in ego_gold if r['id'] in verified])
    artifacts['ego_missing_media'] = write('transfer_ego_missing1453_media.jsonl', missing)

    nl_path = PROJECT/'private/prepare_normlens_v1/normlens_examples.jsonl'
    nb_path = PROJECT/'private/prepare_normbank_v1/normbank_examples.jsonl'
    original_config=json.loads((PROJECT/'configs/hybrid_eta050_train_ht_seed17_v1.template.json').read_text())
    assert sha(nl_path)==original_config['data']['normlens_manifest_sha256']
    assert sha(nb_path)==original_config['data']['normbank_manifest_sha256']
    nl = {r['example_id']: r for r in rows(nl_path) if r['split'] == 'train'}
    nb = {r['example_id']: r for r in rows(nb_path) if r['split'] == 'train'}
    schedule = build_training_schedule(list(nl), list(nb), 17, 3, 'B1')
    selected_nb = {r['normbank_id'] for r in schedule['rows']}
    training = [('normlens', k, r['action']) for k, r in nl.items()]
    training += [('normbank', k, ' '.join(nb[k][f] for f in ('setting','behavior','constraints'))) for k in sorted(selected_nb)]
    index = defaultdict(set)
    for source, item_id, text in training:
        for gram in grams(text):
            index[gram].add((source, item_id))
    candidates = []
    for dataset, units in [('videonorms', video_inputs), ('egonormia', ego_inputs)]:
        for row in units:
            texts = ([row['specific_norm'], row['input']['transcript']] if dataset == 'videonorms'
                     else row['behaviors'] + row['justifications'])
            hits = set()
            for text in texts:
                for gram in grams(text):
                    hits.update(index.get(gram, set()))
            if hits:
                candidates.append({'dataset': dataset, 'id': row['id'],
                                   'training_candidates': [{'source': s, 'id': k} for s, k in sorted(hits)]})
    report = {'status': 'CPU_preparation_complete_not_inference_acceptance', 'artifacts': artifacts,
        'source_sha256': {'egonormia': sha(ego_path), 'normlens_train_manifest': sha(nl_path),
                          'normbank_train_manifest': sha(nb_path),
                          'videonorms_native_input_reference':sha(native_reference_path),
                          'videonorms_serializer': sha(OLD/'scripts/videonorms_runtime.py')},
        'counts': {'videonorms': 542, 'videonorms_source_groups': len({r['group_id'] for r in video}),
                   'videonorms_language': dict(Counter(r['input']['language'] for r in video)),
                   'ego': 1853, 'ego_source_groups': len({r['group_id'] for r in ego_inputs}),
                   'ego_verified_sheets': 400, 'ego_verified_sheet_groups': len({r['group_id'] for r in ego_inputs if r['id'] in verified}),
                   'ego_missing_verified_sheets': 1453, 'normlens_train': len(nl), 'normbank_selected_seed17': len(selected_nb)},
        'training_provenance': 'Original seed17 schedule uses NormLens and NormBank only; no direct VideoNorms/Ego training source. This is not proof of no semantic or pretraining overlap.',
        'videonorms_native_reference': {'all542_previously_serialized':True,'max_tokens':max(r['tokens'] for r in native_rows.values()),'answer_token_ids':[38,39],'visual_tokens':512,'scope':'Existing pinned processor CPU receipt; new runtime must reproduce references. Local default transformer5.2/torch2.13/Pillow12.3 not used to regenerate native inputs.'},
        'lexical_screen': {'rule': 'Exact casefolded8-word ngram against actual seed17 selected training text; no outcomes/labels used',
                           'candidates': candidates, 'interpretation': 'Review candidates, not automatic contamination/exclusion. Not a semantic/Chinese/visual leakage audit.'},
        'unresolved': ['Full1853 media has only400 production-verified sheets; remaining1453 must not silently use descriptions or post-action media.',
                       'UUID1075 groups versus paper1077 and exact Ego4D metadata join remain unresolved.',
                       'VideoNorms32 connected components may retain dependence across common shows; disclose and assess source map.',
                       'Prior benchmark exposure disclosed; neither transfer benchmark is claimed untouched.',
                       'No accepted inference-runtime receipt or final selected SRER exports yet.'],
        'native_endpoints': {'videonorms': 'conditional binary NLL, visual_text G/H, label0=adherence1=violation; accuracy secondary',
                             'egonormia': 'original sensible-set free-generation IoU;256token nativegreedy; invalidparse0; validempty handled by original parser/scorer'},
        'existing_evaluator_traps': ['H1 VideoNorms wrapper hardcodes98, final750 and olddeadline.',
                                     'Original runtime Ego loader hardcodes400/32/5; full1853 requires separate explicit cohort wrapper.',
                                     'Do not substitute H1 joint action/justification accuracy for SRER sensibleIoU.']}
    (ROOT/'audit/transfer_preparation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(report['counts'], indent=2))


if __name__ == '__main__':
    main()
