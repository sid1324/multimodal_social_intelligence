#!/usr/bin/env python3
"""CPU-only, write-once report of frozen first32 generation conditions, per arm.
No protocol selection, primary replacement, missing-run imputation or unexposed-transfer claim.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

from grounded_norm_sft.hashing import sha256_file, sha256_text
from grounded_norm_sft.io_utils import read_json, verify_sidecar, write_once_json, write_once_jsonl
from grounded_norm_sft.metrics.ego import per_item, summarize_items
from grounded_norm_sft.runtime import ego as E
from grounded_norm_sft.runtime.ego_generation_diagnostic import CONDITIONS, TASKS, SCHEMA, PROTOCOL, validate_protocol


class ReportError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ReportError(message)


def checked_run(path, digest):
    path = Path(path)
    man, rows = E.load_run_rows(path, digest)
    require(man.get('schema') == 'gn_ego_run_v1' and man.get('complete') is True and man['failed'] == 0,
            'complete gn_ego_run_v1 required')
    require(read_json(path.parent / 'identity.json', verify=True) == man['identity'], 'identity sidecar differs')
    for row in rows:
        item = path.parent / 'items' / (sha256_text(row['id'])[:32] + '.json')
        require(read_json(item, verify=True) == row, 'item artifact differs from predictions')
    return man, rows


def validate_gen(g, cap, prompt, control, task):
    required = {'raw', 'raw_full', 'token_ids', 'gen_len', 'eos', 'eos_position', 'native_eos_ids',
                'terminator_id', 'terminator_position', 'tokens_after_turn_end', 'cap_hit', 'max_new_tokens',
                'prompt_sha256', 'num_prompt_tokens', 'num_visual_tokens', 'seconds'}
    require(isinstance(g, dict) and required <= g.keys(), 'full NativeGenerator record required')
    require(isinstance(g['raw'], str) and isinstance(g['raw_full'], str), 'raw text required')
    tokens = g['token_ids']
    require(isinstance(tokens, list) and all(type(t) is int for t in tokens), 'invalid token IDs')
    require(type(g['gen_len']) is int and g['gen_len'] == len(tokens) <= cap and
            g['max_new_tokens'] == cap and g['prompt_sha256'] == prompt, 'generation length/cap/prompt differs')
    require(type(g['eos']) is bool and type(g['cap_hit']) is bool, 'EOS/cap flags must be boolean')
    eos = next((k for k, t in enumerate(tokens) if t in g['native_eos_ids']), None)
    term = next((k for k, t in enumerate(tokens) if t == g['terminator_id']), None)
    ends = [p for p in (eos, term) if p is not None]
    require(g['eos_position'] == eos and g['terminator_position'] == term and g['eos'] == (eos is not None)
            and g['cap_hit'] == (len(tokens) >= cap and eos is None)
            and g['tokens_after_turn_end'] == (len(tokens) - min(ends) - 1 if ends else 0), 'token flags inconsistent')
    for key in ('native_eos_ids', 'terminator_id', 'num_visual_tokens'):
        require(g[key] == control[key], 'native configuration or visual tokens changed')
    require(type(g['num_prompt_tokens']) is int and g['num_prompt_tokens'] > 0, 'prompt length invalid')
    require(type(g['num_visual_tokens']) is int and (g['num_visual_tokens'] == 0 if task.endswith('text_only')
            else g['num_visual_tokens'] > 0), 'modality visual tokens invalid')
    require(type(g['seconds']) in (int, float) and math.isfinite(g['seconds']) and g['seconds'] >= 0,
            'generation cost invalid')


def report_arm(root, frozen_sha, primary_path, primary_sha, ids_doc, items, sheets, bound):
    root = Path(root)
    frozen_path = root / 'frozen_comparison.json'
    require(sha256_file(frozen_path) == frozen_sha, 'frozen comparison hash differs')
    f = read_json(frozen_path, verify=True)
    validate_protocol(f['protocol'])
    ident = f['identity']
    arm = ident.get('arm')
    require(arm in ('B0', 'B1') and ident.get('seed') == (17 if arm == 'B1' else None), 'arm/seed invalid')
    pm, primary = checked_run(primary_path, primary_sha)
    E.check_diag_pairing(pm, ident, ids_doc, sheets)
    require(set(E.PAIRED_IDENTITY_KEYS) <= pm['identity'].keys(), 'primary identity fields missing')
    require(pm['identity'].get('seed') is None if arm == 'B0' else
            type(pm['identity'].get('seed')) is int and pm['identity']['seed'] == 17, 'primary seed invalid')
    require(all(r.get('schema') == E.PRED_SCHEMA and r.get('arm') == arm and 'seed' in r and
                type(r['seed']) is type(ident['seed']) and r['seed'] == ident['seed'] for r in primary),
            'primary row identity invalid')
    require(ident.get('phase') == 'ego_eval' and ident.get('cohort') == 'diag32' and
            ident.get('diagnostic_protocol') == PROTOCOL and ident.get('primary_manifest_sha256') == primary_sha,
            'diagnostic identity invalid')
    for key, value in bound.items():
        require(ident.get(key) == value, 'bound identity differs: ' + key)
    ids = ids_doc['ids'][:32]
    require(len(ids) == 32 and ids_doc['diagnostic_ids'] == ids and f['cohort_ids'] == ids, 'exact frozen first32 required')
    failed = sorted(i for i in ids if sheets[i]['status'] == 'decode_failed')
    evaluated = [i for i in ids if i not in failed]
    require(bool(evaluated), 'no evaluated diagnostic items')
    controls = {r['id']: r for r in primary}
    require(set(f['control_rows_sha256']) == set(evaluated) and set(f['prompt_bindings']) == set(evaluated),
            'control/prompt binding cohort differs')
    receipts = []
    for p in Path(primary_path).parent.glob('finalize_receipt_*.json'):
        r = read_json(p, verify=True)
        if sha256_file(p) == f['primary_receipt_sha256']:
            require(r['manifest_sha256'] == primary_sha, 'primary receipt manifest differs')
            receipts.append(r)
    require(len(receipts) == 1, 'bound primary receipt missing')
    for i in evaluated:
        require(f['control_rows_sha256'][i] == sha256_text(json.dumps(controls[i], sort_keys=True)), 'control hash differs')
        b = f['prompt_bindings'][i]
        require(b['sheet_sha256'] == sheets[i]['sheet_sha256'] and set(b['conditions']) == set(CONDITIONS), 'sheet/condition binding differs')
        for c in CONDITIONS:
            require(set(b['conditions'][c]) == set(TASKS), 'prompt task binding differs')
        for task in TASKS:
            require(b['conditions'][CONDITIONS[0]][task] == controls[i][task]['prompt_sha256'] ==
                    b['conditions'][CONDITIONS[1]][task] and b['conditions'][CONDITIONS[2]][task] !=
                    controls[i][task]['prompt_sha256'], 'original/cap/concise prompt bindings invalid')
    summaries, per_rows, manifests = {}, {}, {}
    for condition in CONDITIONS:
        path = root / condition / 'manifest.json'
        digest = verify_sidecar(path)
        man, rows = checked_run(path, digest)
        require(man['identity'] == {**ident, 'condition': condition} and man['cohort_ids'] == ids and
                man['decode_failed'] == failed, 'condition identity/cohort differs')
        manifests[condition] = digest
        condition_receipts = list(path.parent.glob('finalize_receipt_*.json'))
        require(bool(condition_receipts), 'condition receipt missing')
        primary_config = receipts[0].get('provenance', {}).get('native_generation_config')
        require(isinstance(primary_config, dict), 'primary native generation config missing')
        for receipt_path in condition_receipts:
            receipt = read_json(receipt_path, verify=True)
            require(receipt.get('manifest_sha256') == digest, 'condition receipt manifest differs')
            config = receipt.get('provenance', {}).get('native_generation_config')
            require(config == primary_config, 'native decoding configuration differs')
        for row in rows:
            i = row['id']
            require(row.get('schema') == SCHEMA and row.get('arm') == arm and 'seed' in row and
                    type(row['seed']) is type(ident['seed']) and row['seed'] == ident['seed'] and
                    row.get('condition') == condition and type(row.get('reused')) is bool and
                    row['reused'] == (condition == CONDITIONS[0]) and set(row['results']) == set(TASKS), 'row schema/identity/reuse invalid')
            require(row['original_prompt_sha256'] == {t: controls[i][t]['prompt_sha256'] for t in TASKS}, 'original prompt differs')
            for task in TASKS:
                g = row['results'][task]
                validate_gen(g, 512 if condition == CONDITIONS[1] else 256,
                             f['prompt_bindings'][i]['conditions'][condition][task], controls[i][task], task)
                if condition == CONDITIONS[0]:
                    require(g == controls[i][task], 'reused control differs from exact primary generation')
        summaries[condition] = {}
        for task in TASKS:
            per = [per_item(items[r['id']], {'sensible_text_only': r['results'][task]}, task='sensible_text_only') for r in rows]
            gens = [r['results'][task] for r in rows]
            summary = summarize_items(items, per, task='sensible_text_only')
            summary.update(generation_seconds=sum(g['seconds'] for g in gens),
                           mean_generated_tokens=sum(g['gen_len'] for g in gens) / len(gens),
                           total_generated_tokens=sum(g['gen_len'] for g in gens),
                           reused_historical_cost=condition == CONDITIONS[0])
            summaries[condition][task] = summary
            per_rows[condition + '_' + task] = per
    return {'arm': arm, 'identity': ident, 'frozen_comparison_sha256': frozen_sha,
            'primary_manifest_sha256': primary_sha, 'condition_manifests_sha256': manifests,
            'counts': {'frozen': 32, 'evaluated': len(evaluated), 'decode_failed': failed}, 'conditions': summaries,
            'new_generation_seconds': sum(summaries[c][t]['generation_seconds'] for c in CONDITIONS[1:] for t in TASKS)}, per_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ('ids-manifest', 'ids-sha256', 'source', 'source-sha256', 'sheet-manifest', 'sheet-sha256',
                 'protocol-manifest', 'protocol-sha256', 'out-dir'):
        ap.add_argument('--' + flag, required=True)
    ap.add_argument('--run', nargs=4, action='append', metavar=('ROOT', 'FROZEN_SHA', 'PRIMARY_MANIFEST', 'PRIMARY_SHA'), required=True)
    a = ap.parse_args(argv)
    from grounded_norm_sft.data.egonormia import load_final_data_1853
    try:
        require(sha256_file(a.source) == a.source_sha256, 'source hash differs')
        verify_sidecar(a.ids_manifest)
        ids = E.load_ids_manifest(a.ids_manifest, a.ids_sha256)
        E.load_inputs(a.source, ids)  # validates pinned source and re-derives locked subset
        items = load_final_data_1853(a.source, verify_pin=True)['items']
        sheets = E.load_sheet_manifest(a.sheet_manifest, a.sheet_sha256, ids['ids'])
        verify_sidecar(a.sheet_manifest)
        require(sha256_file(a.protocol_manifest) == a.protocol_sha256, 'protocol hash differs')
        validate_protocol(read_json(a.protocol_manifest, verify=True))
        bound = dict(source_sha256=a.source_sha256, ids_manifest_sha256=a.ids_sha256,
                     sheet_manifest_sha256=a.sheet_sha256, protocol_manifest_sha256=a.protocol_sha256)
        reports, per = {}, {}
        for spec in a.run:
            r, p = report_arm(*spec, ids, items, sheets, bound)
            require(r['arm'] not in reports, 'duplicate arm input')
            reports[r['arm']] = r
            per.update({r['arm'] + '_' + k: v for k, v in p.items()})
        out = Path(a.out_dir)
        files = {k: write_once_jsonl(out / (k + '.jsonl'), v) for k, v in sorted(per.items())}
        report = {'schema': 'ego_generation_diagnostic_report_v1', 'diagnostic_only': True,
                  'limitations': 'Exposed benchmark; unknown prior exposure. First32 descriptive generation comparison; no winner selection, accuracy tuning, primary score replacement or missing-arm imputation.',
                  'bound': bound, 'arms': reports, 'per_item_sha256': files,
                  'code_sha256': {'reporter': sha256_file(__file__), 'metrics': sha256_file(sys.modules[per_item.__module__].__file__)}}
        write_once_json(out / 'ego_generation_diagnostic_report.json', report)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print('refused: ' + str(exc), file=sys.stderr)
        return 2
    print('wrote ' + str(out / 'ego_generation_diagnostic_report.json'), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
