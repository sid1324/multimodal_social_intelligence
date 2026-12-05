"""Actual tiny native update/export/reloads followed by strict selected-export verification.

All artifacts are disposable CPU fixtures. Original local processor assets exercise
its production byte-copy contract without pretending the tiny model is the 9B run.
"""
from pathlib import Path
from copy import deepcopy
import json
import pytest
import torch
from test_interventions_reference import setup
from test_interventions_trainer import fixture
from test_interventions_export import SyntheticProcessorAssets
from test_eta050_training import spec
from grounded_norm_sft.interventions.eta050 import validate_protocol
from grounded_norm_sft.interventions.cache import build_record,write_record,digest
from grounded_norm_sft.interventions.reference import acquire
from grounded_norm_sft.interventions.trainer import HybridTrainer
from grounded_norm_sft.interventions.exporting import export_native_adapter
from grounded_norm_sft.interventions.evaluation import verify_export,run_records
from grounded_norm_sft.runtime.pins import processor_assets_digest
from grounded_norm_sft.runtime.checkpoint import save_checkpoint
from grounded_norm_sft.runtime.lora import adapter_sha256
from grounded_norm_sft.io_utils import write_once_json,read_json
from grounded_norm_sft.hashing import sha256_file
ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    # Local pinned assets are optional on other machines; this session has them.
    processor=Path('/tmp/gn-qwen-processor')
    if not processor.exists():pytest.skip('pinned local processor assets unavailable')
    from grounded_norm_sft.interventions.fixture import build
    inputs=build();root=tmp_path_factory.mktemp('eval-native-export');base=root/'base';inputs[0].save_pretrained(base)
    pins=dict(model_sha256=sha256_file(base/'model.safetensors'),processor_sha256=processor_assets_digest(processor)[0],template_sha256=sha256_file(processor/'chat_template.jinja'))
    protocol=validate_protocol(spec());old=fixture(inputs,root/'initial',epochs=3)
    probabilities=acquire(inputs[0],inputs[2],alignment_ids=inputs[3]).probabilities
    record=build_record(inputs[2],probabilities,pins=dict(pins,image_sha256='b'*64),alignment_ids=inputs[3]);path=write_record(root/'support',record)
    trainer=HybridTrainer(old.model,old.schedule,old.nl_in,old.nl_q,old.nb_in,old.nb_q,
        cache_paths={key:path for key in old.nl_in},pins=pins,image_sha256={key:'b'*64 for key in old.nl_in},alignment_ids=inputs[3],protocol_identity=dict(seal_b_sha256='c'*64,checkpoint_reduction='per_family_mean32'),eta=.5,dose_protocol=protocol,expected_lora_total=sum(p.numel() for _,p in old.named_params))
    trainer.run_update(0);run=root/'training';ck=save_checkpoint(run/'checkpoints/epoch0',trainer=trainer,next_update=1,epoch=0,kind='epoch',identity=trainer.identity,log=[])
    selection=dict(selected_epoch=0,checkpoint=ck,identity=trainer.identity);write_once_json(run/'selection.json',selection)
    consumer=dict(code_root='/synthetic/export-consumer',source_snapshot_sha256='e'*64,source_manifest_sha256='f'*64)
    identity=dict(protocol='d'*64,model=pins['model_sha256'],processor=pins['processor_sha256'],template=pins['template_sha256'],arm='H-T',seed='17',seal_b='c'*64,source_snapshot='a'*64,source_manifest='b'*64,selection_sha256=sha256_file(run/'selection.json'),checkpoint_sha256=ck['manifest_sha256'],run_identity_sha256=digest(trainer.identity),schedule_sha256=trainer.identity['schedule_sha256'],support_cache_sha256=trainer.identity['support_cache_sha256'],adapter_sha256=adapter_sha256(dict(trainer.named_params)),dose_protocol_sha256=digest(protocol.as_dict()),**{'export_consumer_'+k:v for k,v in consumer.items()})
    destination=root/'export'
    report=export_native_adapter(trainer.model,destination,base_dir=base,processor=SyntheticProcessorAssets(),processor_dir=processor,fixture_only=False,fixtures=dict(trainer.nl_in),identity=identity)
    seal=ROOT/'provenance/SEAL_A_BASELINE_SCORING_20261023.txt'
    launch=dict(arm='H-T',seed=17,operator_plan=dict(sha256='d'*64),seal_b=dict(sha256='c'*64),authorization=dict(source_snapshot_sha256='a'*64,source_manifest_sha256='b'*64),paths=dict(training_run_dir=str(run)),training_amendment=spec(),scoring_seal=dict(path=str(seal),sha256=sha256_file(seal)),eval=dict(adapter_dir=str(destination),export_report_sha256=sha256_file(destination/'export_report.json'),adapter_config_sha256=sha256_file(destination/'adapter_config.json'),export_consumer=consumer))
    return root,base,trainer,report,launch,pins,inputs[1]


def test_actual_export_proof_and_fresh_hookless_native_eval(exported):
    root,base,trainer,report,launch,pins,serializer=exported
    assert verify_export(launch,pins)==report and len(report['reloads'])==2
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration
    from grounded_norm_sft.runtime.export import assert_native_source
    from grounded_norm_sft.runtime.model import NativeForward
    fresh=Qwen3_5ForConditionalGeneration.from_pretrained(base,local_files_only=True,attn_implementation='eager')
    fresh=PeftModel.from_pretrained(fresh,launch['eval']['adapter_dir'],local_files_only=True,is_trainable=False,autocast_adapter_dtype=False).eval()
    assert not assert_native_source(fresh)['hooks']
    items={'image':deepcopy(next(iter(trainer.nl_in.values()))),
           'text_only':serializer.normlens('text','Run',None,text_only=True),
           'shuffle':deepcopy(next(iter(trainer.nl_in.values()))),
           'normbank_retention':deepcopy(next(iter(trainer.nb_in.values())))}
    items['shuffle'].model_inputs['pixel_values']=torch.as_tensor(items['shuffle'].model_inputs['pixel_values'])+.2
    native=NativeForward(fresh,'cpu')
    from grounded_norm_sft.io_utils import read_jsonl
    for condition,item in items.items():
        item.model_inputs={k:torch.as_tensor(v) for k,v in item.model_inputs.items()}
        task='normbank_retention' if condition=='normbank_retention' else 'normlens'
        reference=native(item,False).log_softmax(-1)[item.answer_token_ids]
        result=run_records(root/('evaluation_'+condition),dict(arm='H-T',seed=17,task=task,condition=condition),[{'example_id':item.example_id}],lambda row:(native(item,False),item.answer_token_ids,item.metadata()),list('DEF' if task=='normbank_retention' else 'ABC'))
        assert result['status']=='complete'
        row=read_jsonl(root/('evaluation_'+condition)/'predictions.jsonl',verify=True)[0]
        torch.testing.assert_close(torch.tensor(row['full_logprobs']),reference,rtol=0,atol=0)



@pytest.mark.parametrize('key,value,match',[
    ('source_snapshot','0'*64,'assets mismatch'),('source_manifest','0'*64,'assets mismatch'),('seal_b','0'*64,'assets mismatch'),
    ('export_consumer_source_snapshot_sha256','0'*64,'export consumer'),
    ('dose_protocol_sha256','0'*64,'dose protocol'),('checkpoint_sha256','0'*64,'selected hybrid checkpoint'),
    ('schedule_sha256','0'*64,'selected hybrid checkpoint'),('support_cache_sha256','0'*64,'selected hybrid checkpoint')])
def test_report_corruption_fails_despite_rehashed_fixture(exported,key,value,match):
    root,base,trainer,report,launch,pins,serializer=exported;path=Path(launch['eval']['adapter_dir'])/'export_report.json';raw=path.read_bytes()
    try:
        bad=deepcopy(report);bad['identity'][key]=value;path.write_text(json.dumps(bad));bound=deepcopy(launch);bound['eval']['export_report_sha256']=sha256_file(path)
        with pytest.raises(ValueError,match=match):verify_export(bound,pins)
    finally:path.write_bytes(raw)


def test_wrong_pins_missing_consumer_and_adapter_bytes_fail(exported):
    root,base,trainer,report,launch,pins,serializer=exported
    with pytest.raises(ValueError,match='assets mismatch'):verify_export(launch,dict(pins,model_sha256='0'*64))
    missing=deepcopy(launch);missing['eval']['export_consumer'].pop('source_manifest_sha256')
    with pytest.raises(ValueError,match='export consumer'):verify_export(missing,pins)
    from safetensors.torch import load_file,save_file
    p=Path(launch['eval']['adapter_dir'])/'adapter_model.safetensors';raw=p.read_bytes()
    try:
        tensors=load_file(str(p));key=next(iter(tensors));tensors[key]=tensors[key]+1;save_file(tensors,str(p))
        with pytest.raises(Exception,match='differs'):verify_export(launch,pins)
    finally:p.write_bytes(raw)
