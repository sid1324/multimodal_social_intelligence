"""Carve a dev split out of train + train_ext and write model-facing task files (no labels) plus private keys.

dev        = 200 items from train+train_ext whose source video was NOT seen by the matched-40 GRPO adapters
             (R0_s0 / R2_s0, seed 0: the first 320 prompts of the seeded schedule in scripts/rl_pilot/grpo_train.py),
             so merge coefficients for those adapters can be selected on items the adapters never trained on.
edit_train = the other 400 items; every steering vector / edit statistic is derived from these only.
train, train_ext and test come from pairwise disjoint source videos and train+train_ext has one item per video, so
dev, edit_train and test are source-disjoint. The test split is not touched here.
"""
import json
import random

from we_common import DATA, MID, OUT, PRIVATE, digest, make_task

N_DEV = 200


def grpo_seen_sources(seed=0, steps=40, prompts=8):
    items = json.loads((MID / 'rl_pilot/upload/train_items.json').read_text())
    order = list(range(len(items)))
    random.Random(f'{seed}:order:0').shuffle(order)  # epoch 0 of grpo_train.py's schedule
    seen = [items[i]['id'] for i in order[:steps * prompts]]
    return {i.split('_')[0] for i in seen}, seen


def main():
    data = json.loads((DATA / 'annotations/final_data.json').read_text())
    split = json.loads((MID / 'splits.json').read_text())
    pool = split['train'] + split['train_ext']
    test_sources = {i.split('_')[0] for i in split['test']}
    assert not {i.split('_')[0] for i in pool} & test_sources
    assert len({i.split('_')[0] for i in pool}) == len(pool)
    seen_sources, seen_ids = grpo_seen_sources()
    clean = sorted((i for i in pool if i.split('_')[0] not in seen_sources), key=lambda i: digest(f'weightedit-dev-v1:{i}'))
    dev = sorted(clean[:N_DEV])
    edit_train = sorted(set(pool) - set(dev))
    PRIVATE.mkdir(parents=True, exist_ok=True)
    for name, ids in (('dev', dev), ('edit_train', edit_train)):
        tasks, key = [], {}
        for i in ids:
            t, k = make_task(i, data[i])
            tasks.append(t)
            key[i] = k
        (OUT / f'tasks_{name}.json').write_text(json.dumps(tasks, indent=1))
        (PRIVATE / f'key_{name}.json').write_text(json.dumps(key, indent=1))
    meta = {'n_dev': len(dev), 'n_edit_train': len(edit_train), 'n_pool': len(pool), 'n_clean_for_dev': len(clean),
            'grpo_seen_items': len(seen_ids), 'grpo_seen_in_pool_by_id': sum(i in set(seen_ids) for i in pool),
            'dev_in_grpo_seen_sources': sum(i.split('_')[0] in seen_sources for i in dev),
            'edit_train_in_grpo_seen_sources': sum(i.split('_')[0] in seen_sources for i in edit_train),
            'dev_from_train': sum(i in set(split['train']) for i in dev), 'dev_from_train_ext': sum(i in set(split['train_ext']) for i in dev),
            'gold_is_none': {'dev': sum(not data[i]['behaviors'][data[i]['correct']] for i in dev),
                             'edit_train': sum(not data[i]['behaviors'][data[i]['correct']] for i in edit_train)}}
    (OUT / 'splits_weightedit.json').write_text(json.dumps({'meta': meta, 'dev': dev, 'edit_train': edit_train}, indent=1))
    print(json.dumps(meta, indent=1))
    # sanity: rebuilding the test tasks with make_task reproduces the project's task file byte for byte
    ref = json.loads((MID / 'lora_pilot/egonormia_tasks.json').read_text())
    assert [make_task(t['id'], data[t['id']])[0] for t in ref] == ref
    print('test tasks reproduce lora_pilot/egonormia_tasks.json: OK')


if __name__ == '__main__':
    main()
