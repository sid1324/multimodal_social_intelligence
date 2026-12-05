"""CPU-only source contracts; no cache writes, model loading or remote access."""
import json
from pathlib import Path
import shutil
import tarfile

import pytest

from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.interventions import acquisition_source as source
from grounded_norm_sft.runtime import source_snapshot

PROJECT = Path(__file__).resolve().parents[1]


def _manifest(root):
    entries = sorted(p for p in root.rglob('*') if p.is_file() and
                     p.name not in ('SHA256SUMS', 'SOURCE_SNAPSHOT_SHA256'))
    (root/'SHA256SUMS').write_text(''.join(f'{sha256_file(p)}  {p.relative_to(root)}\n' for p in entries))


@pytest.fixture
def releases(tmp_path, monkeypatch):
    archive = PROJECT/'provenance/source_snapshot_hybrid_cache_20261023.tar'
    assert sha256_file(archive) == source.ACQUISITION_RELEASE
    old = tmp_path/'releases'/source.ACQUISITION_RELEASE
    old.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(old, filter='data')
    assert sha256_file(old/'SHA256SUMS') == source.ACQUISITION_MANIFEST
    (old/'SOURCE_SNAPSHOT_SHA256').write_text(old.name)
    new = tmp_path/'releases'/('c'*64)
    shutil.copytree(old, new)
    for p in PROJECT.joinpath('src').rglob('*.py'):
        target = new/p.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    (new/'SOURCE_SNAPSHOT_SHA256').write_text(new.name)
    _manifest(new)
    monkeypatch.setattr(source_snapshot, 'REMOTE_ROOT', str(tmp_path))
    return old, new


def verify(old, new):
    source.verify_compatibility(old, new, acquisition_sha256=source.ACQUISITION_RELEASE,
        acquisition_manifest_sha256=source.ACQUISITION_MANIFEST, consumer_sha256=new.name,
        consumer_manifest_sha256=sha256_file(new/'SHA256SUMS'))


def test_real_acquisition_accepts_reviewed_consumer(releases):
    verify(*releases)


@pytest.mark.parametrize('relative', ['src/grounded_norm_sft/interventions/selection.py',
    'src/grounded_norm_sft/runtime/model.py', 'src/grounded_norm_sft/serializer.py',
    'src/grounded_norm_sft/data/images.py', 'configs/runtime_pins.json', 'requirements-runtime.in'])
def test_scientific_and_pin_drift_rejected(releases, relative):
    old, new = releases
    with (new/relative).open('a') as f:
        f.write('\n# scientific drift\n')
    _manifest(new)
    with pytest.raises(ValueError, match='dependency drift'):
        verify(old, new)


def test_pipeline_science_drift_rejected_but_launch_changes_allowed(releases):
    old, new = releases
    p = new/'src/grounded_norm_sft/interventions/launch.py'
    p.write_text(p.read_text()+'\n# launcher metadata only\n')
    _manifest(new)
    verify(old, new)
    p = new/'src/grounded_norm_sft/interventions/pipeline.py'
    p.write_text(p.read_text().replace("split=launch['split']", "split='train'"))
    _manifest(new)
    with pytest.raises(ValueError, match='pipeline source drift'):
        verify(old, new)


def test_pipeline_contract_only_excludes_exact_metadata_hook(tmp_path):
    original = tmp_path/'old.py'
    consumer = tmp_path/'new.py'
    original.write_text("def execute(launch, inputs, command):\n    if command == 'potency':\n        prepare_model()\n")
    consumer.write_text("from .acquisition_source import bind_acquisition_source\ndef execute(launch, inputs, command):\n    if command == 'potency':\n        bind_acquisition_source(launch, inputs)\n        prepare_model()\n")
    assert source._pipeline_contract(original) == source._pipeline_contract(consumer)
    consumer.write_text(consumer.read_text().replace('prepare_model()', 'prepare_other_model()'))
    assert source._pipeline_contract(original) != source._pipeline_contract(consumer)


def test_wrong_acquisition_identity_refused_before_source_access(tmp_path):
    with pytest.raises(ValueError, match='immutable cache acquisition'):
        source.verify_compatibility(tmp_path/'missing', tmp_path/'missing',
            acquisition_sha256='b'*64, acquisition_manifest_sha256=source.ACQUISITION_MANIFEST,
            consumer_sha256='c'*64, consumer_manifest_sha256='d'*64)


def test_cache_hash_binding_is_not_consumer_relabeling(tmp_path, monkeypatch):
    index = tmp_path/'index.json'
    index.write_text('{}')
    monkeypatch.setattr(source, 'verify_compatibility', lambda *a, **k: None)
    launch = dict(cache_index=str(index), cache_index_sha256='wrong',
        paths=dict(code_root='/consumer'), authorization=dict(source_snapshot_sha256='consumer',
        source_manifest_sha256='consumer-manifest'), cache_acquisition_source=dict(code_root='/original',
        source_snapshot_sha256=source.ACQUISITION_RELEASE, source_manifest_sha256=source.ACQUISITION_MANIFEST,
        cache_index_sha256='wrong'))
    with pytest.raises(ValueError, match='index bytes mismatch'):
        source.verify_launch_acquisition(launch)
    launch['cache_acquisition_source']['cache_index_sha256'] = sha256_file(index)
    with pytest.raises(ValueError, match='consumer cache index hashes differ'):
        source.verify_launch_acquisition(launch)
    launch['cache_index_sha256'] = sha256_file(index)
    with pytest.raises(ValueError, match='original accepted cache index required'):
        source.verify_launch_acquisition(launch)
