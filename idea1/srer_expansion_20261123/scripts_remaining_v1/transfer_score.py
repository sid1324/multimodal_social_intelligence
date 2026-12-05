"""Gold-only CPU scoring; inference must never import or receive gold rows."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft/src'))
from grounded_norm_sft.ego.parsers import parse_sensible
from grounded_norm_sft.metrics.ego import set_scores


def keyed(records):
    out = {}
    for row in records:
        if row['id'] in out:
            raise ValueError('Duplicate item ID')
        out[row['id']] = row
    return out


def score(dataset, gold, predictions):
    gold, predictions = keyed(gold), keyed(predictions)
    if not gold or set(gold) != set(predictions):
        raise ValueError('Exact nonempty gold/prediction ID equality required; never drop missing items')
    results = []
    for item_id in sorted(gold):
        g, p = gold[item_id], predictions[item_id]
        if dataset == 'videonorms':
            lp = p['log_probs']
            if len(lp) != 2 or not all(math.isfinite(x) for x in lp) or g['label'] not in (0, 1):
                raise ValueError('Finite binary conditional probabilities required')
            m = max(lp)
            if abs(m + math.log(sum(math.exp(x-m) for x in lp))) > 1e-6:
                raise ValueError('Conditional log probabilities are not normalized; no silent repair')
            result = {'score': -lp[g['label']], 'accuracy': int(lp.index(max(lp)) == g['label'])}
            if 'log_answer_mass' in p:
                if not math.isfinite(p['log_answer_mass']) or p['log_answer_mass']>1e-6:
                    raise ValueError('Invalid answer mass diagnostic')
                result.update(answer_mass=math.exp(p['log_answer_mass']),
                              full_vocabulary_nll=-lp[g['label']]-p['log_answer_mass'])
        elif dataset == 'egonormia':
            parsed = parse_sensible(p['generation']['raw'])
            result = {'score': set_scores(parsed.valid, parsed.indices, frozenset(g['sensible_idx']))['iou'],
                      'parse_valid': parsed.valid, 'parse_reason': parsed.reason}
        else:
            raise ValueError('Unknown endpoint')
        results.append({'id': item_id, 'group_id': g['group_id'], **result})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['videonorms','egonormia'])
    ap.add_argument('--gold', required=True, type=Path)
    ap.add_argument('--predictions', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite score rows')
    inputs = [[json.loads(line) for line in p.read_text().splitlines() if line]
              for p in (args.gold, args.predictions)]
    results = score(args.dataset, *inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in results))
    args.output.with_suffix('.audit.json').write_text(json.dumps({
        'dataset': args.dataset, 'metric': 'conditional_binary_nll' if args.dataset=='videonorms' else 'sensible_set_iou',
        'count': len(results), 'mean': sum(r['score'] for r in results)/len(results),
        'inputs': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.gold,args.predictions)},
        'scores_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2)+'\n')


if __name__ == '__main__':
    main()
