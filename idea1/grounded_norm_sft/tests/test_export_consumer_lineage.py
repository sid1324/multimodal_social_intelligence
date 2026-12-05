"""A consumer may repair export, never rewrite the trained scientific dependencies."""
from pathlib import Path
from shutil import copy2
from copy import deepcopy
import pytest
from grounded_norm_sft.interventions import export_lineage as lineage
from grounded_norm_sft.hashing import sha256_file
ROOT=Path(__file__).resolve().parents[1]


def fixture(tmp_path,monkeypatch):
    # Source snapshot authentication has its own production tests; this fixture
    # isolates the byte-exact compatibility contract with small staged trees.
    monkeypatch.setattr(lineage,'verify_source_snapshot',lambda *a:None)
    old,new=[tmp_path/k for k in ('trained','consumer')]
    for root in (old,new):
        for name in ['src/grounded_norm_sft/interventions/trainer.py','src/grounded_norm_sft/objective.py','src/grounded_norm_sft/serializer.py','src/grounded_norm_sft/schedules.py','src/grounded_norm_sft/runtime/lora.py','src/grounded_norm_sft/interventions/reference.py','configs/runtime_pins.json']:
            dst=root/name;dst.parent.mkdir(parents=True,exist_ok=True);copy2(ROOT/name,dst)
        (root/'SHA256SUMS').write_text('fixture only\n')
    launch={'phase':'hybrid_export','paths':{'code_root':str(old)},'authorization':dict(source_snapshot_sha256='a'*64,source_manifest_sha256=sha256_file(old/'SHA256SUMS')),'export_consumer':dict(code_root=str(new),source_snapshot_sha256='b'*64,source_manifest_sha256=sha256_file(new/'SHA256SUMS'))}
    return launch,old,new


def test_export_only_exact_dependency_boundary(tmp_path,monkeypatch):
    launch,old,new=fixture(tmp_path,monkeypatch);unchanged=deepcopy(launch)
    (new/'src/grounded_norm_sft/interventions/export_pipeline.py').write_text('# consumer export repair\n')
    lineage.verify_export_consumer(launch);assert launch==unchanged
    assert lineage.execution_root(launch)==str(new)
    for name in ['interventions/trainer.py','objective.py','serializer.py','schedules.py','runtime/lora.py','interventions/reference.py']:
        p=new/'src/grounded_norm_sft'/name;raw=p.read_bytes();p.write_bytes(raw+b'\n# drift\n')
        with pytest.raises(ValueError,match='scientific dependency drift'):lineage.verify_export_consumer(launch)
        p.write_bytes(raw)
    p=new/'configs/runtime_pins.json';p.write_text('{}')
    with pytest.raises(ValueError,match='scientific dependency drift'):lineage.verify_export_consumer(launch)


def test_source_manifest_and_phase_fail_closed(tmp_path,monkeypatch):
    launch,old,new=fixture(tmp_path,monkeypatch)
    launch['export_consumer']['source_manifest_sha256']='c'*64
    with pytest.raises(ValueError,match='manifest bytes mismatch'):lineage.verify_export_consumer(launch)
    launch['phase']='hybrid_train'
    with pytest.raises(ValueError,match='export-only'):lineage.verify_export_consumer(launch)


def test_render_uses_consumer_without_rebinding_training_source():
    from grounded_norm_sft.interventions.launch import render_script
    launch={'phase':'hybrid_export','authorization':{'source_snapshot_sha256':'trained'},'paths':{'code_root':'/trained','python':'/python'},'export_consumer':{'code_root':'/export-consumer'},'job':dict(time_limit_minutes=30,account='account',partition='GPU-shared',gres='gpu:h100-80:1',remote_root='/root')}
    original=deepcopy(launch);script=render_script(launch,'/launch.json')
    assert 'PYTHONPATH=/export-consumer/src' in script and launch==original


def test_exact_exporter_dtype_repair_only(tmp_path,monkeypatch):
    launch,old,new=fixture(tmp_path,monkeypatch)
    relative=lineage.EXPORTER_PATH
    repaired=(ROOT/relative).read_bytes()
    previous=repaired.replace(
        b'    # Promote adapter slots before loading FP32 weights; BF16 slots would round them on copy.\n'
        b'    is_trainable=False, autocast_adapter_dtype=True)',
        b'    is_trainable=False, autocast_adapter_dtype=False)',
    )
    a,b=old/relative,new/relative
    a.write_bytes(previous);b.write_bytes(repaired)
    assert (sha256_file(a),sha256_file(b)) == lineage.EXPORTER_DTYPE_REPAIR
    assert relative not in lineage.ALLOWED
    lineage.verify_export_consumer(launch)
    for old_bytes,new_bytes in ((previous,repaired+b'\n# altered exporter\n'),
                                (previous+b'\n# altered source\n',repaired),
                                (repaired,previous)):
        a.write_bytes(old_bytes);b.write_bytes(new_bytes)
        with pytest.raises(ValueError,match='scientific dependency drift'):
            lineage.verify_export_consumer(launch)
