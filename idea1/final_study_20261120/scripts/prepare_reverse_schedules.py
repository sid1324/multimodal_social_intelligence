"""Derive the original reverse-order control without changing core schedules."""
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
                   input_hashes=identity['input_hashes'], schedules=[])
    dest = ROOT/'data/control_schedules'
    dest.mkdir(exist_ok=True)
    for seed in (17, 29, 43):
        source = ROOT/f'data/schedules/curriculum_seed{seed}.json'
        assert sha(source) == expected[str(source.relative_to(ROOT))]
        original = json.loads(source.read_text())
        groups = {task: [u for u in original['units'] if u['task'] == task]
                  for task in ('normbank', 'normlens', 'videonorms')}
        result = dict(original)
        result.update(arm='reverse', status='prepared_not_launch_sealed',
                      units=groups['videonorms']+groups['normlens']+groups['normbank'])
        assert len(result['units']) == original['steps'] == 750
        assert sum(len(u['ids']) for u in result['units']) == 11910
        for task, units in groups.items():
            assert [u for u in result['units'] if u['task'] == task] == units
        path = dest/f'reverse_seed{seed}.json'
        text = json.dumps(result, indent=2, sort_keys=True)+'\n'
        if path.exists() and path.read_text() != text:
            raise ValueError('Existing control schedule differs; never overwrite it')
        path.write_text(text)
        receipt['schedules'].append(dict(path=str(path.relative_to(ROOT)),
            sha256=sha(path), parent_sha256=sha(source), steps=750, examples=11910))
    (ROOT/'audit/reverse_schedule_identity.json').write_text(
        json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
