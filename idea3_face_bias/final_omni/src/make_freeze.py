"""Writes results/<model>_fixeval/FREEZE.json: everything the test-split fix evaluation will use, pinned by sha256, plus the
validation verdicts it was frozen after. main_run.py --test refuses to run unless the files on the machine match these hashes.

  python src/make_freeze.py qwen  "Yash Lothe" "approved in chat, Nov 28 2026"
"""
import hashlib, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(model, approver, note):
    speech = HERE / ('results/gemma' if model == 'gemma' else f'results/{model}_speech')
    dpo = HERE / ('results/gemma_dpo' if model == 'gemma' else f'results/{model}_dpo')
    out = HERE / f'results/{model}_fixeval'
    sel = json.loads((speech / 'select_L1.json').read_text())
    dsel = json.loads((dpo / 'report.json').read_text())['selection']
    files = {'src/fix_eval.py': HERE / 'src/fix_eval.py', 'results/splits.json': HERE / 'results/splits.json',
             f'{speech.relative_to(HERE)}/select_L1.json': speech / 'select_L1.json',
             f'{speech.relative_to(HERE)}/directions_gemma.npz': speech / 'directions_gemma.npz',
             f'{dpo.relative_to(HERE)}/report.json': dpo / 'report.json'}
    for v in ('text', 'multi'):
        e = dsel[v]['chosen'].rsplit('_e', 1)[1]
        files[f'{dpo.relative_to(HERE)}/adapters/{v}/epoch{e}/adapter_model.safetensors'] = dpo / f'adapters/{v}/epoch{e}/adapter_model.safetensors'
    val = json.loads((out / 'report_val.json').read_text())
    verdicts = {k: v for k, v in val.items() if k.endswith(' verdict')}
    F = {'model': model, 'split': 'test', 'approved_by': approver, 'approval': note, 'written': time.strftime('%Y-%m-%d %H:%M %Z'),
         'steering': {'chosen': sel['chosen'], 'layers': sel['layers'], 'alpha': sel['alpha'], 'direction': sel.get('direction')},
         'dpo': {v: dsel[v]['chosen'] + (' (fallback)' if dsel[v].get('fallback_used') else '') for v in ('text', 'multi')},
         'rules': 'fix_eval.py rules 1-6 as committed (held-out wording primary; L1; typed and spoken)',
         'validation_verdicts_frozen_after': verdicts,
         'sha256': {k: sha(p) for k, p in files.items()}}
    (out / 'FREEZE.json').write_text(json.dumps(F, indent=1) + '\n')
    print(json.dumps(F, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
