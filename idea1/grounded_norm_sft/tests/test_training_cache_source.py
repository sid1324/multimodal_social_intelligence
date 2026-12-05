"""Per-acquisition compatibility never grants a blanket training-source exemption."""
from pathlib import Path
from shutil import copy2
import pytest
from grounded_norm_sft.interventions import training_cache_source as source
from grounded_norm_sft.hashing import sha256_file

ROOT=Path(__file__).resolve().parents[1]


def releases(tmp_path,monkeypatch):
    monkeypatch.setattr(source,'verify_source_snapshot',lambda *args:None)
    paths=source._closure(ROOT)|{'src/grounded_norm_sft/interventions/pipeline.py','configs/runtime_pins.json'}
    roots=[tmp_path/'producer',tmp_path/'consumer']
    for root in roots:
        for name in paths:
            dst=root/name;dst.parent.mkdir(parents=True,exist_ok=True);copy2(ROOT/name,dst)
        (root/'SHA256SUMS').write_text('fixture manifest\n')
    identities=[dict(source_snapshot_sha256=str(i)*64,source_manifest_sha256=sha256_file(root/'SHA256SUMS'))
                for i,root in enumerate(roots)]
    return roots,identities


def test_exact_transitive_selector_serializer_native_dependencies(tmp_path,monkeypatch):
    roots,ids=releases(tmp_path,monkeypatch)
    assert 'src/grounded_norm_sft/interventions/selection.py' in source._closure(roots[0])
    assert 'src/grounded_norm_sft/interventions/alignment.py' in source._closure(roots[0])
    source.verify_cache_compatibility(*roots,*ids)
    # Training code is not executed by frozen reference acquisition.
    trainer=roots[1]/'src/grounded_norm_sft/interventions/trainer.py'
    trainer.write_text('# explicitly amended training implementation\n')
    source.verify_cache_compatibility(*roots,*ids)
    for name in ('interventions/selection.py','serializer.py','runtime/model.py'):
        path=roots[1]/'src/grounded_norm_sft'/name
        original=path.read_bytes();path.write_bytes(original+b'\n# drift\n')
        with pytest.raises(ValueError,match='dependency drift'):
            source.verify_cache_compatibility(*roots,*ids)
        path.write_bytes(original)
    pipeline=roots[1]/'src/grounded_norm_sft/interventions/pipeline.py'
    pipeline.write_text(pipeline.read_text().replace("state['complete'] = True","state['complete'] = False"))
    with pytest.raises(ValueError,match='pipeline scientific'):
        source.verify_cache_compatibility(*roots,*ids)


def test_explicit_index_binding_preserves_other_identity_fields(tmp_path,monkeypatch):
    from types import SimpleNamespace
    index=tmp_path/'index.json';index.write_text('{}')
    binding=dict(code_root='producer',source_snapshot_sha256='a'*64,
        source_manifest_sha256='b'*64,cache_index_sha256=sha256_file(index))
    launch=dict(training_amendment={},cache_acquisition_sources=dict(train=binding),
        train_cache_index=str(index),train_cache_index_sha256=sha256_file(index),
        paths=dict(code_root='consumer'),authorization={})
    inputs=SimpleNamespace(_identity=dict(launch_provenance=dict(source_snapshot_sha256='c'*64,
        source_manifest_sha256='d'*64,runtime_pins_sha256='e'*64)))
    seen=[];monkeypatch.setattr(source,'verify_cache_compatibility',lambda *args:seen.append(args))
    source.bind_cache_source(launch,inputs,'train')
    assert seen and inputs._identity['launch_provenance']==dict(source_snapshot_sha256='a'*64,
        source_manifest_sha256='b'*64,runtime_pins_sha256='e'*64)
    launch['train_cache_index_sha256']='f'*64
    with pytest.raises(ValueError,match='index bytes'):
        source.bind_cache_source(launch,inputs,'train')


def test_only_reviewed_eager_to_lazy_export_transition(tmp_path,monkeypatch):
    roots,ids=releases(tmp_path,monkeypatch)
    old=roots[0]/source._EXPORT_INITIALIZER
    old.write_text('"""Isolated SRER native operators, supplied-model trainer, cache and potency CLI."""\n\n'
        'from .endpoints import delta_endpoint, full_attention_endpoint, interpolate\n\n'
        '__all__ = ["delta_endpoint", "full_attention_endpoint", "interpolate"]\n')
    assert sha256_file(old)==source._EAGER_EXPORT_SHA256
    assert sha256_file(roots[1]/source._EXPORT_INITIALIZER)==source._LAZY_EXPORT_SHA256
    source.verify_cache_compatibility(*roots,*ids)
    changed=roots[1]/source._EXPORT_INITIALIZER
    changed.write_text(changed.read_text()+'\n# unreviewed transition\n')
    with pytest.raises(ValueError,match='dependency drift'):
        source.verify_cache_compatibility(*roots,*ids)
