"""Two authenticated source steps; evaluation cannot authorize training/export drift."""
from pathlib import Path
from copy import deepcopy
import pytest
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.interventions import eval_lineage,export_lineage


def setup_chain(tmp_path,monkeypatch):
    monkeypatch.setattr(eval_lineage,'verify_source_snapshot',lambda *a:None)
    monkeypatch.setattr(export_lineage,'verify_source_snapshot',lambda *a:None)
    roots=[tmp_path/n for n in ('trained','exporter','evaluation')]
    for root in roots:
        (root/'src').mkdir(parents=True)
        (root/'src/training.py').write_text('scientific training bytes\n')
        (root/'src/scoring.py').write_text('frozen scoring bytes\n')
        (root/'SHA256SUMS').write_text('fixture manifest\n')
        pipeline=root/'src/grounded_norm_sft/interventions/pipeline.py';pipeline.parent.mkdir(parents=True)
        pipeline.write_text('def cache_inputs():return 1\ndef execute():return 2\n')
    identity=lambda i:dict(code_root=str(roots[i]),source_snapshot_sha256=str(i)*64,source_manifest_sha256=sha256_file(roots[i]/'SHA256SUMS'))
    return dict(phase='hybrid_eval',paths=dict(code_root=str(roots[0])),authorization=identity(0),eval=dict(export_consumer=identity(1)),eval_consumer=identity(2)),roots


def test_two_source_steps_preserve_launch_and_refuse_science_changes(tmp_path,monkeypatch):
    launch,roots=setup_chain(tmp_path,monkeypatch);original=deepcopy(launch)
    new=roots[2]/'src/grounded_norm_sft/interventions/evaluation.py';new.parent.mkdir(parents=True,exist_ok=True);new.write_text('# scoped native evaluation\n')
    pipeline=roots[2]/'src/grounded_norm_sft/interventions/pipeline.py'
    pipeline.write_text('def cache_inputs():return 1\ndef execute():return 3\n')
    eval_lineage.verify_eval_consumer(launch);assert launch==original
    pipeline.write_text('def cache_inputs():return 0\ndef execute():return 3\n')
    with pytest.raises(ValueError,match='acquisition pipeline contract drift'):eval_lineage.verify_eval_consumer(launch)
    pipeline.write_text('def cache_inputs():return 1\ndef execute():return 3\n')
    assert eval_lineage.execution_root(launch)==str(roots[2])
    for root in roots[1:]:
        for name in ('training.py','scoring.py'):
            p=root/'src'/name;before=p.read_bytes();p.write_bytes(before+b'# drift\n')
            with pytest.raises(ValueError,match='scientific dependency drift'):eval_lineage.verify_eval_consumer(launch)
            p.write_bytes(before)
    p=roots[2]/'src/grounded_norm_sft/interventions/export_pipeline.py';p.write_text('# changed exporter is not an eval change\n')
    with pytest.raises(ValueError,match='scientific dependency drift'):eval_lineage.verify_eval_consumer(launch)


def test_bad_phase_source_manifest_or_ambiguous_consumer_refused(tmp_path,monkeypatch):
    launch,roots=setup_chain(tmp_path,monkeypatch)
    for change,match in [(lambda d:d.update(phase='hybrid_train'),'evaluation-only'),(lambda d:d['eval_consumer'].update(source_manifest_sha256='f'*64),'manifest bytes'),(lambda d:d.update(export_consumer=d['eval']['export_consumer']),'distinct actual')]:
        bad=deepcopy(launch);change(bad)
        with pytest.raises(ValueError,match=match):eval_lineage.verify_eval_consumer(bad)


def test_render_honestly_uses_eval_execution_root():
    from grounded_norm_sft.interventions.launch import render_script
    launch=dict(phase='hybrid_eval',authorization=dict(source_snapshot_sha256='trained'),paths=dict(code_root='/trained',python='/python'),eval_consumer=dict(code_root='/native-eval'),job=dict(time_limit_minutes=30,account='account',partition='GPU-shared',gres='gpu:h100-80:1',remote_root='/root'))
    before=deepcopy(launch);text=render_script(launch,'/launch.json')
    assert 'PYTHONPATH=/native-eval/src' in text and ' eval --launch ' in text and launch==before


def test_exact_corrected_exporter_to_identical_eval_chain(tmp_path,monkeypatch):
    launch,roots=setup_chain(tmp_path,monkeypatch)
    project=Path(__file__).resolve().parents[1]
    relative=export_lineage.EXPORTER_PATH
    corrected=(project/relative).read_bytes()
    previous=corrected.replace(
        b'    # Promote adapter slots before loading FP32 weights; BF16 slots would round them on copy.\n'
        b'    is_trainable=False, autocast_adapter_dtype=True)',
        b'    is_trainable=False, autocast_adapter_dtype=False)',
    )
    paths=[root/relative for root in roots]
    for path,raw in zip(paths,(previous,corrected,corrected)):
        path.write_bytes(raw)
    assert tuple(sha256_file(p) for p in paths[:2])==export_lineage.EXPORTER_DTYPE_REPAIR
    lineage_relative='src/grounded_norm_sft/interventions/export_lineage.py'
    lineage_bytes=(project/lineage_relative).read_bytes()
    for root in roots:
        (root/lineage_relative).write_bytes(lineage_bytes)
    assert relative not in eval_lineage.ALLOWED and lineage_relative not in eval_lineage.ALLOWED
    before=deepcopy(launch)
    eval_lineage.verify_eval_consumer(launch)
    assert launch==before
    for raw in (previous,corrected+b'\n# eval exporter drift\n'):
        paths[2].write_bytes(raw)
        with pytest.raises(ValueError,match='evaluation consumer scientific dependency drift'):
            eval_lineage.verify_eval_consumer(launch)
    paths[2].write_bytes(corrected)
    p=roots[2]/lineage_relative
    p.write_bytes(lineage_bytes+b'\n# eval lineage drift\n')
    with pytest.raises(ValueError,match='evaluation consumer scientific dependency drift'):
        eval_lineage.verify_eval_consumer(launch)
    p.write_bytes(lineage_bytes)
    paths[1].write_bytes(corrected+b'\n# unapproved export source\n')
    with pytest.raises(ValueError,match='export consumer scientific dependency drift'):
        eval_lineage.verify_eval_consumer(launch)



def test_exact_successor_accounting_eval_preserves_trained_export_chain(tmp_path,monkeypatch):
    import tarfile
    launch,roots=setup_chain(tmp_path,monkeypatch)
    project=Path(__file__).resolve().parents[1]
    with tarfile.open(project/'provenance/source_snapshot_eta050_eval_dtype_retry_20261024.tar') as archive:
        old_aggregate=archive.extractfile(eval_lineage.AGGREGATE_PATH).read()
        exporter=archive.extractfile(export_lineage.EXPORTER_PATH).read()
        exporter_lineage=archive.extractfile('src/grounded_norm_sft/interventions/export_lineage.py').read()
    trained_exporter=exporter.replace(
        b'    # Promote adapter slots before loading FP32 weights; BF16 slots would round them on copy.\n'
        b'    is_trainable=False, autocast_adapter_dtype=True)',
        b'    is_trainable=False, autocast_adapter_dtype=False)',
    )
    new_aggregate=(project/eval_lineage.AGGREGATE_PATH).read_bytes()
    for i,root in enumerate(roots):
        (root/export_lineage.EXPORTER_PATH).write_bytes(trained_exporter if i==0 else exporter)
        (root/'src/grounded_norm_sft/interventions/export_lineage.py').write_bytes(exporter_lineage)
        (root/eval_lineage.AGGREGATE_PATH).write_bytes(new_aggregate if i==2 else old_aggregate)
    assert tuple(sha256_file(root/eval_lineage.AGGREGATE_PATH) for root in roots[1:])==eval_lineage.AGGREGATE_SUCCESSOR_REPAIR
    assert eval_lineage.AGGREGATE_PATH not in eval_lineage.ALLOWED
    before=deepcopy(launch);eval_lineage.verify_eval_consumer(launch);assert launch==before
    p=roots[2]/eval_lineage.AGGREGATE_PATH
    p.write_bytes(new_aggregate+b'\n# unreviewed accounting change\n')
    with pytest.raises(ValueError,match='evaluation consumer scientific dependency drift'):
        eval_lineage.verify_eval_consumer(launch)
    p.write_bytes(old_aggregate)
    for root in roots[:2]: (root/eval_lineage.AGGREGATE_PATH).write_bytes(new_aggregate)
    with pytest.raises(ValueError,match='evaluation consumer scientific dependency drift'):
        eval_lineage.verify_eval_consumer(launch)
