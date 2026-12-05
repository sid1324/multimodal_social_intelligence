"""Hybrid Ego report provenance is separate from baseline B0/B1 scoring."""
from copy import deepcopy
from pathlib import Path
import pytest
from grounded_norm_sft.io_utils import read_json
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.report_provenance import validate_hybrid_ego_identity

ROOT=Path(__file__).resolve().parents[1]
EXPORT=ROOT/'provenance/psc_ht_export_49792877/runs/hybrid_export/eta050_ht_seed17_e3_v1_fp32_retry_v1/native-adapter/export_report.json'
ACTUAL=ROOT/'provenance/psc_ht_primary_49793634/runs/hybrid_eval/eta050_ht_seed17_e3_v1_200gpuh/eval_H-T_8e4b38f8c390820a/identity.json'


def fixture_identity():
    # Synthetic future Ego identity built from real saved-export metadata. No
    # claim is made that this fixture's loaded receipt or Ego inference occurred.
    old=read_json(ACTUAL);report=read_json(EXPORT);r=report['identity']
    i={k:old[k] for k in ('phase','arm','seed','pins_sha256') if k in old}
    i.update(schema='gn_hybrid_ego_eval_v1',pins_sha256='a'*64,
        source_sha256='b'*64,ids_manifest_sha256='c'*64,sheet_manifest_sha256='d'*64,
        seal_a_sha256=old['seal_a_sha256'],transfer_seal_sha256='e'*64,
        seal_b_sha256=old['seal_b_sha256'],operator_plan_sha256=old['operator_plan_sha256'],
        trained_source_snapshot_sha256=old['trained_source_snapshot_sha256'],
        adapter_export_report_sha256=sha256_file(EXPORT),adapter_config_sha256=old['adapter_config_sha256'],
        checkpoint_sha256=r['checkpoint_sha256'],export_consumer=old['export_consumer'],
        eval_consumer=old['eval_consumer'],model_pins=old['model_pins'],
        max_new_tokens=256,max_prompt_tokens=2048,template_sha256=
        __import__('grounded_norm_sft.prompts',fromlist=['verify_ego_template_hashes']).verify_ego_template_hashes())
    i['loaded_adapter_verification']=dict(schema='gn_hybrid_loaded_adapter_v1',checked_before_inference=True,
        loader_autocast_adapter_dtype=True,saved_dtype='torch.float32',loaded_dtype='torch.float32',finite=True,
        bitwise_equal=True,tensor_count=48,saved_tensor_sha256='1'*64,loaded_tensor_sha256='1'*64,
        checkpoint_adapter_sha256=r['adapter_sha256'],adapter_file_sha256='2'*64,
        export_report_sha256=i['adapter_export_report_sha256'],adapter_config_sha256=i['adapter_config_sha256'],
        checkpoint_sha256=i['checkpoint_sha256'],base_parameter_dtype_counts_before={'torch.bfloat16':760},
        base_parameter_dtype_counts_after={'torch.bfloat16':760})
    return i


def test_report_guard_accepts_explicit_schema_and_keeps_real_arm():
    i=fixture_identity()
    result=validate_hybrid_ego_identity(i,export_report=EXPORT)
    assert i['arm']=='H-T' and i['schema']=='gn_hybrid_ego_eval_v1'
    assert result['identity']['arm']=='H-T'


@pytest.mark.parametrize('key,value',[
    ('schema','gn_hybrid_eval_v1'),('arm','B1'),('seed',29),
    ('seal_b_sha256','0'*64),('trained_source_snapshot_sha256','0'*64),
    ('export_consumer',{}),('eval_consumer',{}),('checkpoint_sha256','0'*64),
    ('loaded_adapter_verification',None),('max_new_tokens',512)])
def test_report_guard_refuses_wrong_lineage_or_missing_proof(key,value):
    i=fixture_identity();i[key]=value
    with pytest.raises(ValueError):validate_hybrid_ego_identity(i,export_report=EXPORT)


def test_report_guard_refuses_bf16_inference_receipt():
    i=fixture_identity();i['loaded_adapter_verification']['loaded_dtype']='torch.bfloat16'
    with pytest.raises(ValueError,match='loaded-adapter'):
        validate_hybrid_ego_identity(i,export_report=EXPORT)


@pytest.mark.parametrize('partial',[False,True])
def test_scorer_real_join_and_unchanged_metrics_with_synthetic_asset_fixture(tmp_path,monkeypatch,partial):
    import importlib.util,sys,json
    from types import SimpleNamespace
    from grounded_norm_sft.runtime import ego as runtime
    from grounded_norm_sft.data import egonormia as data
    from test_score_ego_run import ITEMS,IDS,IDS_DOC,sheets,gen
    spec=importlib.util.spec_from_file_location('hybrid_score',ROOT/'scripts/score_hybrid_ego_run.py')
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    identity=fixture_identity();identity['cohort']='full400'
    config=json.loads((ROOT/'configs/ego_b1_full400_aggregate100gpuh_lineage_retry_v1.template.json').read_text())
    source=ROOT.parents[1]/'analysis1_verified/data/egonormia/final_data.json'
    identity.update(source_sha256=sha256_file(source),ids_manifest_sha256=config['ego']['ids_manifest_sha256'],
        sheet_manifest_sha256=config['ego']['sheet_manifest_sha256'],
        pins_sha256='ce23477b896b681c421c8edb5a3addfc524e8558d00942c51d7326e2d32c039a',
        transfer_seal_sha256='df7d8e7ef392c0d5c622e32a47e79ca765a82e46242a0743e19bf1a03b0d2bd6')
    files={}
    for label,key in (('training_seal','seal_a_sha256'),('seal_b','seal_b_sha256'),('operator_plan','operator_plan_sha256')):
        p=tmp_path/label;p.write_text(label);identity[key]=sha256_file(p);files[label]=str(p)
    # Synthetic export fixture rebinds the synthetic seals only; real export is never edited.
    report=read_json(EXPORT);report['identity'].update(seal_b=identity['seal_b_sha256'],protocol=identity['operator_plan_sha256'])
    export=tmp_path/'export_report.json';export.write_text(json.dumps(report))
    (tmp_path/'adapter_config.json').write_bytes((EXPORT.parent/'adapter_config.json').read_bytes())
    identity['adapter_export_report_sha256']=sha256_file(export)
    identity['loaded_adapter_verification']['export_report_sha256']=sha256_file(export)
    def row(i):
        return dict(id=i,arm='H-T',seed=17,schema=runtime.PRED_SCHEMA,best=gen('2'),justification=gen('2'),
            sensible=gen('[1, 2]'),sensible_text_only=gen('[1]'))
    run=runtime.EgoRun(tmp_path/'run',identity,IDS,{'e5'},row,())
    run.open();run.run();run.finalize({'synthetic':True})
    if partial:
        # A profile is not a primary even if all its own IDs were generated.
        identity['cohort']='profile5'
        for name in ('identity.json','manifest.json'):
            p=tmp_path/'run'/name;obj=read_json(p)
            if name=='manifest.json':obj['identity']=identity
            else:obj=identity
            p.write_text(json.dumps(obj));Path(str(p)+'.sha256').write_text(sha256_file(p)+'  '+p.name+'\n')
    monkeypatch.setattr(runtime,'load_ids_manifest',lambda *a:IDS_DOC)
    monkeypatch.setattr(runtime,'load_sheet_manifest',lambda *a:sheets())
    monkeypatch.setattr(data,'load_final_data_1853',lambda *a,**kw:{'items':ITEMS})
    monkeypatch.setattr(data,'locked_subset',lambda *a:IDS)
    a=SimpleNamespace(manifest=str(tmp_path/'run/manifest.json'),manifest_sha256=sha256_file(tmp_path/'run/manifest.json'),
        export_report=str(export),transfer_seal=str(ROOT/'provenance/SEAL_A_HYBRID_EGO_TRANSFER_EXTENSION_20261025.txt'),
        source=str(source),ids_manifest='fixture',sheet_manifest='fixture',out_dir=str(tmp_path/'out'),
        diag_manifest=None,diag_sha256=None,**files)
    if partial:
        with pytest.raises(ValueError,match='full400 primary'):scorer.score(a)
        assert not (tmp_path/'out').exists()
    else:
        result=scorer.score(a)
        assert result['identity']['arm']=='H-T' and result['arm']['sensible_iou']==1
        assert result['counts']['evaluated']==5 and result['diagnostics']=={}
        assert result['diagnostic_limitation']
