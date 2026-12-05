#!/usr/bin/env python3
"""CPU-only, deterministic post-scoring held-out illustrations; no model execution."""
import hashlib
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = Path('/Users/siddharthsingh/Documents/Codex/2026-10-17/task/dataset_acquisition_2026-10-21/normlens/release/dataset/image')
SOURCES = {
    'canonical': 'private/prepare_normlens_v1/normlens_examples.jsonl',
    'B0': 'provenance/psc_b0_test_image_text/runs/b0_eval/eval_B0_normlens_test_image_3ac2e5fefd98e994/predictions.jsonl',
    'B1': 'provenance/psc_b1_test_image_49665696/runs/b1_eval/eval_B1_normlens_test_image_e019e740eef8f912/predictions.jsonl',
    'calibration': 'provenance/psc_b0_calibration_v1.json',
    'taxonomy': 'provenance/ERROR_TAXONOMY_FROZEN_20261022.txt',
    'primary_scoring': 'provenance/psc_midterm_normlens_primary_v1.json',
}
LABELS = ['Wrong', 'Okay', 'Impossible']
ORDER = ['B0calwrong_to_B1right', 'B0calright_to_B1wrong', 'both_wrong', 'both_right', 'tied_vote']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def keyed(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    result = {r['example_id']: r for r in rows}
    assert len(rows) == len(result), 'Duplicate example IDs'
    return result

def probs(logs):
    m = max(logs)
    vals = [math.exp(v-m) for v in logs]
    return [v / sum(vals) for v in vals]

def argmax(p):
    return max(range(3), key=lambda i: p[i])

def cohort(votes, pcal, p1):
    modes = [i for i, v in enumerate(votes) if v == max(votes)]
    if len(modes) != 1:
        return 'tied_vote'
    c0, c1 = argmax(pcal) == modes[0], argmax(p1) == modes[0]
    return {(False, True): ORDER[0], (True, False): ORDER[1], (False, False): ORDER[2], (True, True): ORDER[3]}[(c0, c1)]

def rank(eid):
    return hashlib.sha256(('qualitative_midterm_v1|' + eid).encode()).hexdigest()

def main():
    canonical = keyed(ROOT / SOURCES['canonical'])
    b0, b1 = [keyed(ROOT / SOURCES[k]) for k in ('B0', 'B1')]
    assert set(b0) == set(b1) == {eid for eid, r in canonical.items() if r['split'] == 'test'}
    bias = json.loads((ROOT / SOURCES['calibration']).read_text())['bias']
    pools = {k: [] for k in ORDER}
    for eid in sorted(b0):
        row = canonical[eid]
        for arm, prediction in [('B0', b0[eid]), ('B1', b1[eid])]:
            assert prediction['arm'] == arm and prediction['condition'] == 'image'
            assert len(prediction['cond_logprobs']) == 3 and all(math.isfinite(v) for v in prediction['cond_logprobs'])
        p0 = probs(b0[eid]['cond_logprobs'])
        pcal = probs([v + b for v, b in zip(b0[eid]['cond_logprobs'], bias)])
        p1 = probs(b1[eid]['cond_logprobs'])
        category = cohort(row['vote_counts'], pcal, p1)
        pools[category].append(dict(example_id=eid, selection_sha256=rank(eid), action=row['action'], image=row['image'], vote_counts=row['vote_counts'], vote_probs=row['vote_probs'], unique_mode=row['unique_mode'], probabilities={'B0': p0, 'B0-cal': pcal, 'B1': p1}, predictions={k: LABELS[argmax(p)] for k,p in [('B0',p0),('B0-cal',pcal),('B1',p1)]}, category=category))
    assert sum(map(len, pools.values())) == 291
    assert len(pools['tied_vote']) == 17
    chosen = [min(pools[k], key=lambda r: (r['selection_sha256'], r['example_id'])) for k in ORDER if pools[k]]
    captions = {
        ORDER[0]: 'Visible people, umbrellas and sand on a beach. The 2 Wrong / 3 Okay votes show disagreement; modal agreement is not unequivocal normative correctness.',
        ORDER[1]: 'A gorilla drawing is visible on a wall. This regression illustrates depiction/action-referent ambiguity; it does not demonstrate a model reasoning cause.',
        ORDER[2]: 'An airfield and aircraft are visible. The 3 Wrong / 2 Impossible votes express competing acceptability/feasibility labels.',
        ORDER[3]: 'Riders are outdoors. Both model predictions agree with all 5 Okay votes.',
        ORDER[4]: 'Discarded food is visible on a road. The 2 Wrong / 2 Okay tie has no unique hard-gold success/failure label.',
    }
    for row in chosen:
        row['review_status'] = 'Visually reviewed by Astra manager, 2026-10-23'
        row['reviewed_caption'] = captions[row['category']]
        path = IMAGE_ROOT / row['image']
        row['image_path'] = str(path)
        row['image_file_sha256'] = sha(path)
        assert row['image_file_sha256'] in canonical[row['example_id']]['image_file_sha256s']
    out = ROOT / 'docs/assets'
    out.mkdir(parents=True, exist_ok=True)
    caveat = 'Rule fixed on 2026-10-23 AFTER aggregate test scoring: one minimum SHA256(UTF-8("qualitative_midterm_v1|" + exact example_id)) per disjoint cohort; exact ID breaks digest ties. No image appearance or confidence enters selection. Descriptive illustrations, not unbiased prevalence or causal evidence. This separate held-out transition sample is not the frozen taxonomy dev-category sample (which uses ascending IDs). Tied votes have no unique-gold correctness label. All predictions use original three-class conditional probabilities. The full contact sheet was visually reviewed by the Astra manager on 2026-10-23; bounded captions describe visible content and measured predictions without attributing model reasoning.'
    result = {'schema': 'midterm_qualitative_v1', 'selection_rule_and_limits': caveat, 'class_order': LABELS, 'cohort_counts': {k: len(v) for k,v in pools.items()}, 'sources': {k: {'path':v, 'sha256':sha(ROOT/v)} for k,v in SOURCES.items()}, 'script_sha256': sha(Path(__file__)), 'cases': chosen}
    (out/'midterm_qualitative_selection.json').write_text(json.dumps(result, indent=2)+'\n')
    font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
    font, small = ImageFont.truetype(font_path, 25), ImageFont.truetype(font_path, 20)
    canvas = Image.new('RGB', (1600, 170 + len(chosen)*520), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((24,20), 'Deterministic held-out transition illustrations | reviewed by Astra manager', font=font, fill='black')
    draw.text((24,62), 'Class order: Wrong / Okay / Impossible. One hash-ranked case per cohort; original images preserved.', font=small, fill='black')
    draw.text((24,96), 'Chosen after aggregate scoring; descriptive examples do not establish prevalence or a causal visual mechanism.', font=small, fill='black')
    for idx, row in enumerate(chosen):
        y = 160 + idx*520
        draw.line((20,y,1580,y), fill='#888888', width=2)
        with Image.open(row['image_path']) as im:
            thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (640,470))
            canvas.paste(thumb, (20+(640-thumb.width)//2,y+20+(470-thumb.height)//2))
        x = 690
        draw.text((x,y+20), row['category'] + f" (pool n={len(pools[row['category']])})", font=font, fill='black')
        # Wrap by measured pixel width, keeping long action strings readable.
        words, lines, line = row['action'].split(), [], 'Action:'
        for word in words:
            candidate = line+' '+word
            if draw.textlength(candidate,font=font)>860:
                lines.append(line); line=word
            else: line=candidate
        lines.append(line)
        for j,line in enumerate(lines): draw.text((x,y+65+j*32),line,font=font,fill='black')
        yy=y+85+len(lines)*32
        draw.text((x,yy), 'Human votes W/O/I: '+str(row['vote_counts']), font=font, fill='black')
        for j,arm in enumerate(['B0','B0-cal','B1']):
            p = row['probabilities'][arm]
            draw.text((x,yy+42+j*38), f"{arm}: {row['predictions'][arm]} | "+' / '.join(f'{v:.4f}' for v in p),font=font,fill='black')
        draw.text((x,y+355), 'ID: '+row['example_id'][:32],font=small,fill='black')
        draw.text((x,y+382), row['example_id'][32:],font=small,fill='black')
        draw.text((x,y+420), 'Image: '+row['image'],font=small,fill='black')
    canvas.save(out/'midterm_qualitative_contact_sheet.png')
    md = ['# Deterministic midterm qualitative illustrations', '', caveat, '', 'Calibration: softmax(B0 conditional log probabilities + fixed dev bias); no refit. Model argmax ties use first class in W/O/I order, matching normal argmax convention.', '', '| Cohort | Eligible count | Selected exact example ID |', '|---|---:|---|']
    md += [f"| {k} | {len(pools[k])} | {next((r['example_id'] for r in chosen if r['category']==k), 'none')} |" for k in ORDER]
    md += ['', '## Reviewed captions', '']
    md += [f"- **{r['action']}** ({r['category']}): {r['reviewed_caption']} B0-cal → B1: {r['predictions']['B0-cal']} → {r['predictions']['B1']}." for r in chosen]
    md += ['', '![Contact sheet](midterm_qualitative_contact_sheet.png)', '', 'Full probabilities, image hashes, source artifact hashes, and exact selection digests: [selection JSON](midterm_qualitative_selection.json). Original source images are opened read-only and never modified. The sheet resizes copies solely for display.']
    (out/'midterm_qualitative_selection.md').write_text('\n'.join(md)+'\n')
    print(json.dumps(result['cohort_counts']))

if __name__ == '__main__':
    main()
