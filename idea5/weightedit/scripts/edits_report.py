"""Auto-generated per-checkpoint facts for EDITS.md (so no number is transcribed by hand).

For every checkpoint in checkpoints/manifest.json: path, what EDIT.json says was changed, what VERIFY.json measured
(per-tensor difference norms against base), the dev result through the stock generation pipeline with the paired
contrast to base, and the commands to run it on test. Prints Markdown.
usage: edits_report.py > output/idea5-weightedit/sweeps/edits_auto.md
"""
import json

import we_common as wc
from score import contrast, load_rows, score_rows, summary

CD = 'cd scripts/weightedit\n'
DIRECT = '../../.venv/bin/python run_eval.py --ckpt {n} --split test --format direct'
EXTRA = ('\n../../.venv/bin/python run_eval.py --ckpt {n} --split test --format forced\n'
         '../../.venv/bin/python run_tf.py   --ckpt {n} --split test --mask-none')
SOCIAL = '\n../../.venv/bin/python run_eval.py --ckpt {n} --split test --format social'


def commands(name, edited):
    """Edited checkpoints: direct, forced, masked. Controls: direct. Task-arithmetic arm and its controls: also social."""
    c = CD + DIRECT + (EXTRA if edited else '') + (SOCIAL if name in ('ta_r0_a2', 'ctrl_ta_rand0_a2', 'ctrl_ta_r0_neg2') else '')
    return c.format(n=name)


def dev_line(name, key, base):
    path = wc.OUT / 'results/dev/direct' / f'{name}.jsonl'
    if not path.exists():
        return None, 'dev generation run: not done'
    s = score_rows(load_rows('dev', 'direct', name), key, 'direct')
    if len(s) < len(key):
        return None, f'dev generation run: incomplete ({len(s)}/{len(key)})'
    v = summary(s, sorted(s))
    c = contrast(s, base, sorted(key))
    return s, (f"dev, stock generation, direct prompt (n={v['n']}): joint {v['joint']:.3f}, action {v['action']:.3f}, justification {v['justification']:.3f}, "
               f"parse failures {v['parse_fail']:.3f}, \"None\" picks {v['none_action']:.3f} / {v['none_justification']:.3f} (action / justification). "
               f"Paired vs base: {100 * c['diff']:+.1f} pp [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}], fixed {c['fixed']}, broken {c['broken']}, exact McNemar p = {c['p']:.3g}")


def describe(meta):
    m = meta.get('method', '')
    if 'steering' in m:
        fit = meta.get('readout_fit', {}).get('chosen', {})
        s = (f"direction `{meta['direction']}`" + (f" rescaled to the norm of `{meta['norm_matched_to']}`" if meta.get('norm_matched_to') else '')
             + f", layer {meta['layer']}, scale {meta['scale']:g}; tensor `{meta['tensor']}`; rank 2; added vector norms "
             f"{meta['steer_norm_A']:.2f} (action position) and {meta['steer_norm_J']:.2f} (justification position); read-out norms "
             f"{meta['readout_norm_A']:.4f} / {meta['readout_norm_J']:.4f}; read-out ridge lam={fit.get('lam')}, beta={fit.get('beta')}")
        return s
    if 'task arithmetic' in m:
        lo, med, hi = meta['delta_fro_min_median_max']
        s = (f"alpha {meta['alpha']:g} x (lora_alpha/r = {meta['lora_scale']:g}) x B A merged into {meta['n_matrices']} matrices (q,k,v,o,gate,up,down of 36 "
             f"decoder layers), rank {meta['rank']} each; per-matrix delta Frobenius norm min/median/max {lo:.4f}/{med:.4f}/{hi:.4f}, total {meta['delta_fro_total']:.3f}")
        if meta.get('stacked_steering'):
            s += f"; plus stacked steering edit {meta['stacked_steering']}"
        return s
    if 'orthogonalization' in m:
        return (f"subspace of the `none` direction at layer {meta['layer_of_direction']} (2-d: action and justification vectors) projected out of the output "
                f"matrices of {meta['k']} components: {', '.join(meta['components'])}" + (f"; CONTROL subspace: {meta['control']}" if meta.get('control') else ''))
    return m


def main():
    manifest = json.loads((wc.CKPT / 'manifest.json').read_text())
    key = wc.load_key('dev')
    base = score_rows(load_rows('dev', 'direct', 'base'), key, 'direct')
    b = summary(base, sorted(base))
    print(f"Base, dev, stock generation, direct prompt (n={b['n']}): joint {b['joint']:.3f}, action {b['action']:.3f}, justification {b['justification']:.3f}, "
          f"parse failures {b['parse_fail']:.3f}, \"None\" picks {b['none_action']:.3f} / {b['none_justification']:.3f}.\n")
    groups = list(manifest['arms']) + [None] + list(manifest.get('built_but_not_in_test_list', []))
    for arm in groups:
        if arm is None:
            print('### 6.2 Built and verified, not in the test list\n')
            continue
        for name, role in [(arm['name'], 'edited' + (': ' + arm['note'] if arm.get('note') else ''))] + [(c, f"control for `{arm['name']}`") for c in arm['controls']]:
            dest = wc.CKPT / name
            meta = json.loads((dest / 'EDIT.json').read_text())
            print(f'#### `{name}`\n\nRole: {role}.\n')
            print(f'- Path: `{dest}`')
            print(f'- Edit: {describe(meta)}')
            vp = dest / 'VERIFY.json'
            if vp.exists():
                v = json.loads(vp.read_text())
                d = v['differing']
                fro = sorted(r['diff_fro'] for r in d)
                rel = sorted(r['rel'] for r in d)
                ranks = sorted({r['rank'] for r in d if 'rank' in r})
                e2 = [r['energy_top2'] for r in d if 'energy_top2' in r]
                e16 = [r['energy_top16'] for r in d if 'energy_top16' in r]
                e18 = [r['energy_top18'] for r in d if 'energy_top18' in r]
                print(f"- Verified against base: {v['n_differing']} tensor(s) differ (list equals EDIT.json: {v['matches_EDIT_json']}); "
                      f"{v['tensors_bit_identical_in_rewritten_shards']} other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: "
                      f"{len(v['identical_shard_files'])} of 4. |edited - base|_F: min {fro[0]:.4g}, median {fro[len(fro) // 2]:.4g}, max {fro[-1]:.4g}; relative to |W|_F: "
                      f"median {rel[len(rel) // 2]:.3g}, max {rel[-1]:.3g}. Share of the difference's squared norm in its top 2 / 16 / 18 singular "
                      f"directions (first {len(e2)} tensors): min {min(e2):.4f} / {min(e16):.4f} / {min(e18):.4f}. "
                      f"Stored dtype of the edited tensors: {sorted({r['dtype_edited'] for r in d})}.")
                if len(d) > 8:
                    print(f'  - the per-tensor list (names, norms) is in `{vp}`')
                if len(d) <= 8:
                    for r in d:
                        print(f"  - `{r['tensor']}` {r['shape']}: |diff|_F = {r['diff_fro']:.4f}, |W|_F = {r['base_fro']:.2f}, max |diff| = {r['diff_absmax']:.4g}")
            else:
                print('- Verified against base: NOT RUN')
            cosr = [t['bf16_cosine_realised_vs_intended'] for t in meta['edited_tensors'] if 'bf16_cosine_realised_vs_intended' in t]
            if cosr:
                print(f"- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min {min(cosr):.5f}, max {max(cosr):.5f}.")
            else:
                print('- Stored in float32 (the update is below bf16 resolution: rounded to bf16, the cosine with the intended update is about 0.33).')
            _, line = dev_line(name, key, base)
            print(f'- {line}')
            print(f"- Test commands:\n\n```\n{commands(name, role.startswith('edited'))}\n```\n")


if __name__ == '__main__':
    main()
