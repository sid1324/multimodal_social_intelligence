"""Prepare source-only controls without modifying the frozen core schedules."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    identity = json.loads((ROOT/'audit/schedule_identity.json').read_text())
    expected = {r['path']: r['sha256'] for r in identity['schedules']}
    receipt = dict(status='prepared_not_accepted_or_submitted',
                   scope='Same per-source exposures; fewer total updates than the combined arms',
                   input_hashes=identity['input_hashes'], schedules=[])
    dest = ROOT/'data/control_schedules'
    dest.mkdir(exist_ok=True)
    for seed in (17,29,43):
        parent = ROOT/f'data/schedules/curriculum_seed{seed}.json'
        assert sha(parent) == expected[str(parent.relative_to(ROOT))]
        original = json.loads(parent.read_text())
        for task, count in [('normbank',1395),('normlens',1395),('videonorms',1180)]:
            units = [u for u in original['units'] if u['task']==task]
            exposures = Counter(i for u in units for i in u['ids'])
            assert len(exposures)==count and set(exposures.values())=={3}
            assert {u['epoch'] for u in units}=={0,1,2}
            result = dict(original, arm=f'{task}_only',
                          status='prepared_not_launch_sealed', units=units,
                          steps=len(units), examples=sum(exposures.values()))
            path = dest/f'{task}_only_seed{seed}.json'
            text = json.dumps(result,indent=2,sort_keys=True)+'\n'
            if path.exists() and path.read_text()!=text:
                raise ValueError('Existing source control differs; never overwrite')
            path.write_text(text)
            receipt['schedules'].append(dict(path=str(path.relative_to(ROOT)),
                sha256=sha(path),parent_sha256=sha(parent),source=task,seed=seed,
                steps=len(units),examples=sum(exposures.values()),unique_examples=count))
    (ROOT/'audit/source_schedule_identity.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
