"""Offline, read-only validation of the published source/aggregate snapshot."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / 'idea1/RESULTS_INDEX.md'

def verify():
    manifest = json.loads((ROOT / 'idea1/research_sync/source_manifest.json').read_text())
    errors = []
    counts = {'files': 0, 'python_syntax': 0, 'json': 0, 'index_links': 0}
    secret_patterns = [r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
                       r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,}|AKIA[A-Z0-9]{16})\b',
                       r'(?:X-Amz-Signature|X-Goog-Signature|access_token=)[A-Za-z0-9%=&_-]+']
    for row in manifest['files']:
        relative = Path(row['repository_path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'idea1':
            errors.append('out-of-scope path: ' + str(relative))
            continue
        p = ROOT / relative
        if not p.is_file():
            errors.append('missing: ' + str(relative))
            continue
        content = p.read_bytes()
        if hashlib.sha256(content).hexdigest() != row['published_sha256']:
            errors.append('hash mismatch: ' + str(relative))
        counts['files'] += 1
        if p.suffix in {'.pdf', '.png'}:
            continue
        text = content.decode('utf-8')
        if any(re.search(pattern, text) for pattern in secret_patterns):
            errors.append('credential-pattern match (value suppressed): ' + str(relative))
        if p.suffix == '.json':
            json.loads(text)
            counts['json'] += 1
        if p.suffix == '.py':
            ast.parse(text, filename=str(relative))
            counts['python_syntax'] += 1
    for link in re.findall(r'\]\(([^)]+)\)', INDEX.read_text()):
        if '://' not in link and not link.startswith('#'):
            target = INDEX.parent / link.split('#')[0]
            if not target.exists():
                errors.append('broken index link: ' + link)
            counts['index_links'] += 1
    result = json.loads((ROOT / 'idea1/srer_expansion_20261123/mixed_random_order_v1/final_eval_colab_v1/final_primary_results.json').read_text())
    assert result['n_items'] == 918 and result['n_groups'] == 711
    assert result['counts'] == {'baseline': 450, 'random': 463}
    assert abs(result['mean_difference'] - (463 - 450) / 918) < 1e-12
    assert result['paired_source_and_seed_bootstrap_95ci'][0] < 0 < result['paired_source_and_seed_bootstrap_95ci'][1]
    report = {'status': 'passed' if not errors else 'failed', 'counts': counts, 'errors': errors,
              'scope': 'Published hashes, JSON, Python syntax, index links, common credential patterns and final aggregate arithmetic; not GPU or raw-data reproduction.'}
    print(json.dumps(report, indent=2))
    return bool(errors)

if __name__ == '__main__':
    raise SystemExit(verify())
