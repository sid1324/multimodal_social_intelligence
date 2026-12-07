"""Collateral-damage check for one checkpoint: 200 MMBench-EN dev questions (greedy) and WikiText-2 perplexity.

MMBench prompt: [hint] question, lettered options, "Answer with the option's letter from the given choices
directly." (the usual MMBench instruction); max 8 new tokens; first A-D letter is the prediction.
Perplexity: token-level NLL of the first ~2,500 words of WikiText-2 test (raw text, no chat template), in
non-overlapping windows of 512 tokens, through the language model only.
No answer key is read here. usage: run_general.py --ckpt base|<name or path> [--name NAME]
Output: output/idea5-weightedit/results/general/<name>.json
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import we_common as wc
from run_eval import resolve

GEN = wc.ROOT / 'data/general_bench/prepared'


def mmbench_prompt(t):
    lines = ([t['hint']] if t.get('hint') else []) + [t['question']] + [f'{k}. {v}' for k, v in t['options'].items()]
    return '\n'.join(lines) + "\nAnswer with the option's letter from the given choices directly."


def perplexity(model, processor, window=512):
    tok = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    ids = tok.encode((GEN / 'wikitext2_test_head.txt').read_text(), add_special_tokens=False)
    nll, n = 0.0, 0
    lm = model.language_model
    for s in range(0, len(ids) - 1, window):
        chunk = ids[s:s + window + 1]
        if len(chunk) < 2:
            break
        lm._rope_deltas, lm._position_ids = None, None
        x = mx.array([chunk[:-1]])
        logits = lm(x).logits.astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(chunk[1:])
        nll += float(-mx.take_along_axis(lp[0], tgt[:, None], axis=-1).sum().item())
        n += len(chunk) - 1
    return {'tokens': n, 'nll': nll / n, 'ppl': float(np.exp(nll / n))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    name = args.name or (args.ckpt if args.ckpt == 'base' else Path(args.ckpt).name)
    dest = wc.OUT / 'results/general' / f'{name}.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print('exists', dest)
        return
    model, processor, config = wc.load_model(resolve(args.ckpt))
    tasks = json.loads((GEN / 'mmbench_tasks.json').read_text())[:args.limit]
    rows, t0 = [], time.time()
    for n, t in enumerate(tasks, 1):
        reply = wc.generate_reply(model, processor, config, mmbench_prompt(t), str(GEN / 'mmbench_images' / t['image']), 8)
        rows.append({'id': t['id'], 'reply': reply})
        if n % 50 == 0:
            print(name, 'mmbench', n, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    ppl = perplexity(model, processor)
    dest.write_text(json.dumps({'name': name, 'mmbench': rows, 'wikitext2': ppl}, indent=1))
    print('GENERAL_DONE', name, ppl)


if __name__ == '__main__':
    main()
