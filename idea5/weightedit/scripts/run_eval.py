"""Greedy EgoNormia evaluation of one checkpoint on one split and prompt format, locally with mlx_vlm (resumable).

No answer key is read here: raw replies are written and scored separately (score.py).
usage: run_eval.py --ckpt base|<checkpoint dir name or path> --split test|dev|edit_train --format direct|forced|social
                   [--name NAME] [--limit N]
Output: output/idea5-weightedit/results/<split>/<format>/<name>.jsonl  (one JSON row per item)
"""
import argparse
import json
import time
from pathlib import Path

import we_common as wc


def resolve(ckpt):
    if ckpt == 'base':
        return wc.BASE
    p = Path(ckpt)
    return p if p.is_absolute() else wc.CKPT / ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', required=True, choices=['test', 'dev', 'edit_train'])
    ap.add_argument('--format', required=True, choices=['direct', 'forced', 'social'])
    ap.add_argument('--name')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    name = args.name or (args.ckpt if args.ckpt == 'base' else Path(args.ckpt).name)
    dest = wc.OUT / 'results' / args.split / args.format / f'{name}.jsonl'
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)['id'] for line in dest.open()} if dest.exists() else set()
    tasks = [t for t in wc.load_tasks(args.split)[:args.limit] if t['id'] not in done]
    if not tasks:
        print('nothing to do', dest)
        return
    path = resolve(args.ckpt)
    model, processor, config = wc.load_model(path)
    t0 = time.time()
    with dest.open('a') as f:
        for n, task in enumerate(tasks, 1):
            t = time.time()
            reply = wc.generate_reply(model, processor, config, wc.PROMPT[args.format](task), wc.image_path(task),
                                      wc.MAX_NEW[args.format])
            a, j = wc.parse(args.format, reply)
            f.write(json.dumps({'id': task['id'], 'reply': reply, 'action_position': a, 'justification_position': j,
                                'seconds': round(time.time() - t, 2)}) + '\n')
            f.flush()
            if n % 25 == 0 or n == len(tasks):
                print(f'{name} {args.split}/{args.format} {n}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    print('EVAL_DONE', name, args.split, args.format, str(path))


if __name__ == '__main__':
    main()
