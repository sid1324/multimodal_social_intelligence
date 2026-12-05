"""CPU-only frozen NormLens dev taxonomy; no new predictions or model selection."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from grounded_norm_sft.metrics.normlens import per_seed_values, summarize
from grounded_norm_sft.metrics.calibration import calibrated_rows

MANIFEST = 'private/prepare_normlens_v1/normlens_examples.jsonl'
B0 = 'provenance/psc_b0_dev_49607437/runs/b0_eval/eval_B0_normlens_dev_image_9cdafc627b31c188/predictions.jsonl'
B1 = 'provenance/psc_b1_complete_49659163/runs/b1_train/b1_seed17_e3_5f4efe0f2e83e59f/dev_epoch2/predictions.jsonl'
FREEZE = 'provenance/ERROR_TAXONOMY_FROZEN_20261022.txt'
CAL = 'provenance/psc_b0_calibration_v1.json'

def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()

def read(path):
    return [json.loads(x) for x in (ROOT / path).read_text().splitlines() if x]

def flags(r, label):
    g, p = r['gold'], r['pred']
    return dict(feasibility_crossing=g is not None and ((g == 2) != (p == 2)),
                contextual_swap=g in (0, 1) and p in (0, 1) and g != p,
                ambiguous=sum(q > 0 for q in label['vote_probs']) > 1,
                modal_tie=g is None,
                correct=None if g is None else g == p)

def select(rows, predicate):
    return sorted(r['example_id'] for r in rows if predicate(r))[:3]

def analyze(native, labels, ids, calibrated=False):
    seeds = per_seed_values(native, labels, ids, 'image')
    if len(seeds) != 1:
        raise ValueError('This scoped report requires exactly one seed per arm')
    per = list(next(iter(seeds.values())).values())
    source = {r['example_id']: r for r in native}
    for r in per:
        e = labels[r['example_id']]
        r.update(flags(r, e), action=e['action'], image=e['image'], vote_probs=e['vote_probs'],
                 normalized_vote_entropy=e['normalized_entropy'],
                 predictive_entropy=float(-sum(p * np.log(p) for p in r['p'] if p > 0)))
        if calibrated:
            r['format_failure'] = None
            r.update(valid_mass=None)
        else:
            raw = source[r['example_id']]
            if not isinstance(raw.get('argmax_is_answer'), bool):
                raise ValueError('Missing full-vocabulary argmax evidence')
            if raw['argmax_is_answer'] != (raw['argmax_token_id'] in raw['answer_token_ids']):
                raise ValueError('Inconsistent argmax evidence')
            r['format_failure'] = not raw['argmax_is_answer']
    hard = [r for r in per if r['gold'] is not None]
    wo = [r for r in hard if r['gold'] in (0, 1)]
    categories = {}
    for key, eligible in [('feasibility_crossing', hard), ('contextual_swap', wo), ('ambiguous', per), ('format_failure', [] if calibrated else per)]:
        categories[key] = dict(count=None if calibrated and key == 'format_failure' else sum(bool(r[key]) for r in eligible), denominator=len(eligible))
    categories['suspected_image_neglect'] = dict(status='UNAVAILABLE', count=None, denominator=0,
        missing_paired_rows=len(ids), missing_shuffle=len(ids), missing_text_only=len(ids),
        probability_and_vote_nll_changes=None)
    examples = {}
    for key in ['feasibility_crossing', 'contextual_swap', 'ambiguous', 'format_failure']:
        qualifying = [r for r in per if r[key] is True]
        # Flag absence is not necessarily a correct prediction.
        if key == 'ambiguous':
            successes = select(qualifying, lambda r: r['correct'] is True)
            failures = select(qualifying, lambda r: r['correct'] is False)
            ties = select(qualifying, lambda r: r['modal_tie'])
        else:
            eligible = hard if key == 'feasibility_crossing' else wo if key == 'contextual_swap' else per
            successes = select(eligible, lambda r: r[key] is False)
            failures = select(qualifying, lambda r: True)
            ties = []
        examples[key] = {('correct' if key == 'ambiguous' else 'flag_absent_not_necessarily_correct'): successes, 'failures': failures, 'tied_modal_no_correctness': ties}
    examples['general_correct'] = select(hard, lambda r: r['correct'])
    return dict(condition='image', seed=next(iter(seeds)), categories=categories,
                feasibility_directions=dict(impossible_to_wrong_okay=sum(r['gold']==2 and r['pred']!=2 for r in hard),
                    wrong_okay_to_impossible=sum(r['gold']!=2 and r['pred']==2 for r in hard)),
                ambiguous_unique_modal_disagreements=sum(r['ambiguous'] and r['correct'] is False for r in per),
                ambiguity_detail=dict(ties=dict(count=sum(r['modal_tie'] for r in per), denominator=len(per)),
                    unique_modal_disagreements=dict(count=sum(r['ambiguous'] and r['correct'] is False for r in per), denominator=sum(r['ambiguous'] and r['gold'] is not None for r in per))),
                modal_ties=sum(r['modal_tie'] for r in per), summary=summarize(per, labels), examples=examples, rows=per)

def contact_sheets(arms, dest):
    """Optional read-only image inspection, one sheet per arm with category labels."""
    from PIL import Image, ImageDraw
    import textwrap
    image_root = Path('/Users/siddharthsingh/Documents/Codex/2026-10-17/task/dataset_acquisition_2026-10-21/normlens/release/dataset/image')
    status = {}
    for name, arm in arms.items():
        selected = {}
        for cat, buckets in arm['examples'].items():
            if isinstance(buckets, list): buckets = {'correct': buckets}
            for bucket, ids in buckets.items():
                for i in ids: selected.setdefault(i, []).append(f'{cat}: {bucket}')
        byid = {r['example_id']: r for r in arm['rows']}
        canvas = Image.new('RGB', (1200, 420 * ((len(selected)+2)//3)), 'white')
        draw = ImageDraw.Draw(canvas)
        missing = []
        for j, i in enumerate(sorted(selected)):
            r = byid[i]
            x, y = (j % 3)*400, (j//3)*420
            try:
                with Image.open(image_root/r['image']) as im:
                    im = im.convert('RGB'); im.thumbnail((390, 190)); canvas.paste(im, (x, y))
            except (OSError, ValueError): missing.append(i)
            lines = [name+' / image', i, r['action'], 'votes: '+str(r['vote_probs']),
                     'p: '+str([round(v,4) for v in r['p']]),
                     'gold/pred: '+str(r['gold'])+'/'+str(r['pred'])] + selected[i]
            yy = y+195
            for line in lines:
                for part in textwrap.wrap(line, width=57):
                    draw.text((x+4, yy), part, fill='black'); yy += 12
        target = dest / (name+'_selected_cases.png')
        canvas.save(target)
        status[name] = dict(file=target.name, selected_unique_rows=len(selected), missing_images=missing)
    return status

def main():
    labels = {r['example_id']: r for r in read(MANIFEST) if r['split'] == 'dev'}
    ids = sorted(labels)
    assert len(ids) == 296
    assert sha(MANIFEST) == '2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f'
    b0, b1 = read(B0), read(B1)
    cal = json.loads((ROOT / CAL).read_text())
    assert sha(B0) == cal['predictions_sha256']
    # Match the existing calibration canonical sorted-ID JSON hash.
    assert hashlib.sha256(json.dumps(ids, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest() == cal['dev_ids_sha256']
    arms = {'B0': analyze(b0, labels, ids), 'B1-selected-epoch2-seed17': analyze(b1, labels, ids),
            'B0-cal': analyze(calibrated_rows(b0, cal['bias']), labels, ids, True)}
    out = dict(scope='dev descriptive; mechanical analysis complete; no causal/context labels',
               manager_review='Astra manager reviewed the B1 selected-case contact sheet only; no claim that all sheets were reviewed.',
               class_order=['Wrong', 'Okay', 'Impossible'], selection_rule='ascending immutable example_id, up to three per eligible sample',
               sample_semantics='For feasibility/context/format: flag_absent_not_necessarily_correct means absence of the specific flag within its eligible set; ambiguity and general correct samples use unique-modal correctness. Ties never receive correctness.',
               provenance={p: sha(p) for p in [MANIFEST, B0, B1, FREEZE, CAL]}, dev_ids=ids, arms=arms)
    dest = ROOT / 'provenance/dev_taxonomy_20261023'
    dest.mkdir(exist_ok=True)
    out['contact_sheets'] = contact_sheets(arms, dest)
    (dest / 'analysis.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    lines = ['# Frozen dev taxonomy descriptive analysis', '', 'Mechanical analysis complete. The Astra manager reviewed the B1 selected-case contact sheet only. Annotation-derived ambiguity and model-error flags only; no subjective context or causal explanations. All three arms have all 296 image-condition predictions; scorer validation passed. B0-cal is dev-fit descriptive calibration, not held-out performance.', '', 'Class order: Wrong, Okay, Impossible. Flags overlap. Complete per-row continuous vote entropy, predictive entropy, mass, probabilities and NLL are in analysis.json. Native format denominator 296; B0-cal format/mass N/A.', '', '| Arm | Feasibility / unique | Impossible → W/O | W/O → Impossible | W↔O / W/O | Ambiguous / all | Ties | Format / all |', '|---|---|---|---|---|---|---|---|']
    for name, a in arms.items():
        c, d = a['categories'], a['feasibility_directions']
        val = lambda k: f"{c[k]['count']}/{c[k]['denominator']}" if c[k]['count'] is not None else 'N/A'
        lines.append(f"| {name} | {val('feasibility_crossing')} | {d['impossible_to_wrong_okay']} | {d['wrong_okay_to_impossible']} | {val('contextual_swap')} | {val('ambiguous')} | {a['modal_ties']} | {val('format_failure')} |")
    lines += ['', 'Suspected image neglect is UNAVAILABLE for every arm: denominator 0; missing complete paired conditions for 296 rows, with 296 shuffle and 296 text-only missing. Probability/NLL changes cannot be computed. No GPU work was performed.', '', out['sample_semantics'], '']
    for name, a in arms.items():
        lines += [f'## {name}', '', f"Confusion matrix (gold rows, predicted columns): `{a['summary']['confusion_gold_by_pred']}`", '']
        byid = {r['example_id']: r for r in a['rows']}
        for category, buckets in a['examples'].items():
            if isinstance(buckets, list): buckets = {'correct': buckets}
            for bucket, chosen in buckets.items():
                lines += [f'### {category}: {bucket} (selected {len(chosen)})', '']
                for i in chosen:
                    r = byid[i]
                    lines += [f"- `{i}` — {r['action']}; image `{r['image']}`; votes {r['vote_probs']}; predicted {[round(v,6) for v in r['p']]}; gold {r['gold']}; prediction {r['pred']}; image/{name}."]
                lines.append('')
    (dest / 'analysis.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({name: a['categories'] for name,a in arms.items()}, indent=2))

if __name__ == '__main__': main()
