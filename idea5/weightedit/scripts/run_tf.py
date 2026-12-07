"""Teacher-forced run of one checkpoint on the direct prompt, optionally with the "None" digit masked at decoding.

usage: run_tf.py --ckpt base|<name or path> --split test|dev|edit_train [--mask-none | --none-penalty LAMBDA] [--name NAME]
Output: output/idea5-weightedit/results/<split>/<tf|masked|penalty>/<name>.jsonl (same row format as run_eval.py plus
digit log-probabilities; no answer key is read here)
"""
import argparse
import json
from pathlib import Path

import we_common as wc
import we_hooks as wh
import we_tf
from run_eval import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', required=True, choices=['test', 'dev', 'edit_train'])
    ap.add_argument('--mask-none', action='store_true')
    ap.add_argument('--none-penalty', type=float, help='subtract this many nats from the None digit logit at both decision positions')
    ap.add_argument('--name')
    ap.add_argument('--prompt', default='direct', choices=['direct', 'cue', 'neutral'])
    args = ap.parse_args()
    name = args.name or (args.ckpt if args.ckpt == 'base' else Path(args.ckpt).name)
    fmt = 'masked' if args.mask_none else 'penalty' if args.none_penalty is not None else 'tf'
    if args.prompt != 'direct':
        fmt = f'tf_{args.prompt}'
    dest = wc.OUT / 'results' / args.split / fmt / f'{name}.jsonl'
    if dest.exists():
        print('exists', dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    model, processor, config = wc.load_model(resolve(args.ckpt))
    wh.install(model)
    rows = we_tf.tf_rows(model, processor, config, wc.load_tasks(args.split), mask_none=args.mask_none, log=f'{name} {args.split}/{fmt}',
                         none_penalty=args.none_penalty, prompt=args.prompt)
    dest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print('TF_DONE', name, args.split, fmt)


if __name__ == '__main__':
    main()
