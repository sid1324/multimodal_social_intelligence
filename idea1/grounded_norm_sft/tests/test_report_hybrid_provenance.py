"""Hybrid report branches preserve actual schema/lineage and never certify inference precision."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from test_report_normlens_conditions import fixture as conditions_fixture, module as conditions
from test_report_normbank_retention import fixture as retention_fixture, module as retention
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import write_once_json,write_once_bytes,read_json
from grounded_norm_sft.report_provenance import HYBRID_ARMS,validate_hybrid_identity
from grounded_norm_sft.constants import REMOTE_ROOT

ROOT=Path(__file__).resolve().parents[1]
ACTUAL=ROOT/'provenance/psc_ht_primary_49793634/runs/hybrid_eval/eta050_ht_seed17_e3_v1_200gpuh/eval_H-T_8e4b38f8c390820a'
EXPORT=ROOT/'provenance/psc_ht_export_49792877/runs/hybrid_export/eta050_ht_seed17_e3_v1_fp32_retry_v1/native-adapter/export_report.json'


def rewrite_fixture(path,obj,rows=False):
    # Rewrite synthetic test fixtures only; production artifacts remain write-once.
    path=Path(path);path.write_text(''.join(json.dumps(row)+'\n' for row in obj) if rows else json.dumps(obj)+'\n')
    path.with_name(path.name+'.sha256').write_text(sha256_file(path)+'  '+path.name+'\n')


def hybrid_fixture(tmp_path,arm,task):
    args=conditions_fixture(tmp_path,arm=arm) if task=='normlens' else retention_fixture(tmp_path,arm=arm)
    args.artifact_diagnostic=True
    if task=='normlens':
        seal_sha=args.seal_a_sha256
    else:
        scoring=tmp_path/'scoring.txt';write_once_bytes(scoring,b'SYNTHETIC scoring fixture only')
        args.scoring_seal=str(scoring);seal_sha=sha256_file(scoring)
    pins=dict(model_sha256='a'*64,processor_sha256='b'*64,template_sha256='c'*64)
    exporter=dict(code_root=REMOTE_ROOT+'/releases/'+'d'*64,source_snapshot_sha256='d'*64,source_manifest_sha256='e'*64)
    consumer=dict(code_root=REMOTE_ROOT+'/releases/'+'f'*64,source_snapshot_sha256='f'*64,source_manifest_sha256='1'*64)
    config=tmp_path/'adapter_config.json';write_once_json(config,dict(fixture_only=True))
    export=dict(passed=True,fixture_only=True,identity=dict(arm=arm,seed='17',checkpoint_sha256='2'*64,
        seal_b='3'*64,protocol='4'*64,source_snapshot='5'*64,model='a'*64,processor='b'*64,template='c'*64,
        **{'export_consumer_'+k:v for k,v in exporter.items()}),
        reloads=[dict(passed=True,adapter=dict(bitwise_equal=True)) for _ in range(2)])
    export_path=tmp_path/'hybrid-export.json';write_once_json(export_path,export);args.export_report=str(export_path)
    paths=[args.image,args.text_only,args.shuffle] if task=='normlens' else [args.predictions]
    for filename in paths:
        path=Path(filename);manifest=read_json(path.parent/'manifest.json');old=manifest['identity']
        identity={k:old[k] for k in ('arm','task','split','condition','data_manifest_sha256','expected_ids_sha256','answer_letters','shuffle_map_sha256')}
        identity.update(schema='gn_hybrid_eval_v1',phase='hybrid_eval',seed=17,model_pins=pins,
            scoring_seal_sha256=seal_sha,seal_a_sha256=(args.protocol_seal_sha256 if task!='normlens' else '6'*64),
            seal_b_sha256='3'*64,operator_plan_sha256='4'*64,trained_source_snapshot_sha256='5'*64,
            export_report_sha256=sha256_file(export_path),checkpoint_sha256='2'*64,
            adapter_config_sha256=sha256_file(config),export_consumer=exporter,eval_consumer=consumer)
        rows=[json.loads(row) for row in path.read_text().splitlines()]
        for row in rows:row['seed']=17
        rewrite_fixture(path,rows,rows=True);rewrite_fixture(path.parent/'identity.json',identity)
        manifest.update(identity=identity,predictions_sha256=sha256_file(path));rewrite_fixture(path.parent/'manifest.json',manifest)
    return args


@pytest.mark.parametrize('arm',HYBRID_ARMS)
@pytest.mark.parametrize('task',['normlens','normbank_retention'])
def test_hybrid_reports_accept_schema_without_relabeling(tmp_path,arm,task):
    args=hybrid_fixture(tmp_path,arm,task)
    result=(conditions if task=='normlens' else retention).report(args)
    assert result['arm']==arm and result['limitations']
    provenance=result['inputs']['export_report']
    assert provenance['provenance_verified_saved_export'] is True
    assert provenance['inference_adapter_identity_unverified'] is True
    identities=result['identities'].values() if task=='normlens' else [result['identity']]
    assert all(i['schema']=='gn_hybrid_eval_v1' and i['arm']==arm and i['seed']==17 for i in identities)


@pytest.mark.parametrize('field,value',[
    ('arm','H-R'),('seed',29),('checkpoint_sha256','0'*64),('seal_b_sha256','0'*64),
    ('trained_source_snapshot_sha256','0'*64),('model_pins',{}),('export_consumer',{}),('eval_consumer',{}),
    ('schema','baseline_runtime_v1'),('export_report_sha256','0'*64),('scoring_seal_sha256','0'*64)])
def test_actual_hybrid_identity_drift_refused(field,value):
    identity=read_json(ACTUAL/'identity.json',verify=True);identity[field]=value
    with pytest.raises(ValueError):
        validate_hybrid_identity(identity,arm='H-T',task='normlens',condition='image',export_report=EXPORT,
            scoring_seal_sha256='61f71b05ba9b46193dde8a7ab1b48e76c1c53e3f5365004652882980d754f1c6')


def test_actual_hybrid_manifest_and_saved_export_are_distinct_from_inference_verification():
    manifest=read_json(ACTUAL/'manifest.json',verify=True);identity=read_json(ACTUAL/'identity.json',verify=True)
    assert manifest['schema']=='gn_native_eval_v2_resumable' and manifest['identity']==identity
    assert manifest['complete'] and manifest['predicted']==291 and manifest['failed']==0
    result=validate_hybrid_identity(identity,arm='H-T',task='normlens',condition='image',export_report=EXPORT,
        scoring_seal_sha256='61f71b05ba9b46193dde8a7ab1b48e76c1c53e3f5365004652882980d754f1c6')
    assert result['provenance_verified_saved_export'] and result['inference_adapter_identity_unverified']


@pytest.mark.parametrize('task',['normlens','normbank_retention'])
def test_hybrid_scientific_complete_report_refused_without_explicit_diagnostic(tmp_path,task):
    args=hybrid_fixture(tmp_path,'H-T',task);args.artifact_diagnostic=False
    with pytest.raises(ValueError,match='scientific-complete report refused'):
        (conditions if task=='normlens' else retention).report(args)


def test_image_only_diagnostic_does_not_invent_missing_controls(tmp_path):
    args=hybrid_fixture(tmp_path,'H-T','normlens');args.image_only=True;args.artifact_diagnostic=False
    args.text_only=None;args.shuffle=None
    result=conditions.report(args)
    assert result['schema']=='normlens_image_artifact_diagnostic_v1'
    assert set(result['summaries'])=={'image'} and result['image_dependence'] is None
    assert result['limitations']


def test_partial_conditions_without_image_only_refused(tmp_path):
    args=hybrid_fixture(tmp_path,'H-T','normlens');args.shuffle=None
    with pytest.raises(ValueError,match='complete condition report requires'):
        conditions.report(args)


def attach_loaded_proof(args,task):
    export=read_json(args.export_report);export['identity']['adapter_sha256']='9'*64
    rewrite_fixture(args.export_report,export)
    paths=[args.image,args.text_only,args.shuffle] if task=='normlens' else [args.predictions]
    for filename in paths:
        path=Path(filename);identity=read_json(path.parent/'identity.json')
        identity['export_report_sha256']=sha256_file(args.export_report)
        identity['loaded_adapter_verification']=dict(schema='gn_hybrid_loaded_adapter_v1',
            checked_before_inference=True,loader_autocast_adapter_dtype=True,tensor_count=304,
            saved_dtype='torch.float32',loaded_dtype='torch.float32',finite=True,bitwise_equal=True,
            saved_tensor_sha256='8'*64,loaded_tensor_sha256='8'*64,checkpoint_adapter_sha256='9'*64,
            adapter_file_sha256='7'*64,export_report_sha256=identity['export_report_sha256'],
            adapter_config_sha256=identity['adapter_config_sha256'],checkpoint_sha256=identity['checkpoint_sha256'],
            base_parameter_dtype_counts_before={'torch.bfloat16':760},base_parameter_dtype_counts_after={'torch.bfloat16':760})
        rewrite_fixture(path.parent/'identity.json',identity)
        manifest=read_json(path.parent/'manifest.json');manifest['identity']=identity
        rewrite_fixture(path.parent/'manifest.json',manifest)


@pytest.mark.parametrize('task',['normlens','normbank_retention'])
def test_scientific_hybrid_report_requires_and_accepts_bound_loaded_proof(tmp_path,task):
    args=hybrid_fixture(tmp_path,'H-T',task);args.artifact_diagnostic=False
    attach_loaded_proof(args,task)
    result=(conditions if task=='normlens' else retention).report(args)
    assert 'limitations' not in result
    proof=result['inputs']['export_report']
    assert proof['provenance_verified_saved_export'] and not proof['inference_adapter_identity_unverified']
    assert proof['loaded_adapter_verification']['checked_before_inference'] is True


@pytest.mark.parametrize('field,value',[
    ('schema','untrusted'),('loaded_dtype','torch.bfloat16'),('finite',False),('bitwise_equal',False),
    ('checked_before_inference',False),('loader_autocast_adapter_dtype',False),('tensor_count',0),
    ('saved_tensor_sha256','0'*64),('checkpoint_adapter_sha256','0'*64),('checkpoint_sha256','0'*64),
    ('export_report_sha256','0'*64),('adapter_config_sha256','0'*64),('base_parameter_dtype_counts_after',{'torch.float32':760})])
def test_scientific_hybrid_report_rejects_invalid_loaded_proof_even_diagnostic(tmp_path,field,value):
    args=hybrid_fixture(tmp_path,'H-T','normlens');attach_loaded_proof(args,'normlens')
    path=Path(args.image).parent
    identity=read_json(path/'identity.json');identity['loaded_adapter_verification'][field]=value
    rewrite_fixture(path/'identity.json',identity)
    manifest=read_json(path/'manifest.json');manifest['identity']=identity;rewrite_fixture(path/'manifest.json',manifest)
    with pytest.raises(ValueError,match='loaded-adapter'):
        conditions.report(args)
