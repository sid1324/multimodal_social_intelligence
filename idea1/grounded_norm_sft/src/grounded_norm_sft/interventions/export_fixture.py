"""Executable CPU-only train/resume/C2/selected-export fixture, with no authority claims."""
from pathlib import Path
import json
from .fixture import build, training_fixture
from .training import train_model
from .export_pipeline import export_selected


class SyntheticProcessorAssets:
    class tokenizer:
        eos_token_id = None
        pad_token_id = None

    def save_pretrained(self, path):
        (path / 'synthetic_processor.json').write_text(json.dumps(dict(fixture_only=True)))


def run(output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    base, _, _, _, _ = build()
    base.save_pretrained(root / 'base', safe_serialization=True)
    del base
    model, trainer, dev, budget = training_fixture(root, epochs=2)
    first = train_model(model, trainer, dev, root / 'run', budget=budget,
        max_updates=1, update_reserve_s=.01, dev_reserve_s=.01)
    if first['status'] != 'paused' or first['next_update'] != 1:
        raise ValueError('fixture must pause at first completed epoch')
    del model, trainer, dev
    model, trainer, dev, budget = training_fixture(root, epochs=2)
    second = train_model(model, trainer, dev, root / 'run', budget=budget,
        resume=True, update_reserve_s=.01, dev_reserve_s=.01)
    if second['status'] != 'complete' or second['c2']['status'] == 'UNAVAILABLE':
        raise ValueError('fixture requires actual complete resume and C2')
    report = export_selected(model, trainer, root / 'run', processor=SyntheticProcessorAssets(),
        fixtures=dict(trainer.nl_in), base_dir=root / 'base', destination=root / 'export',
        identity={k:'tiny-random-cpu-fixture' for k in ('protocol','model','processor','template')},
        budget=budget, timeout=120, fixture_only=True)
    report.update(checkpoint_resume_verified=True, c2_status=second['c2']['status'])
    return report
