import pytest
import torch
from grounded_norm_sft.interventions.evaluation import run_records, verify_export, ARMS
from grounded_norm_sft.io_utils import read_json, read_jsonl
from grounded_norm_sft.runtime.errors import RuntimeContractError


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('task,condition', [('normlens','image'),('normlens','text_only'),('normlens','shuffle'),('normbank_retention','normbank_retention')])
def test_native_rows_resume_keep_actual_identity(tmp_path, arm, task, condition):
    identity = dict(arm=arm, seed=29, task=task, condition=condition, checkpoint_sha256='fixed-export')
    calls = []
    def forward(rec):
        calls.append(rec['example_id'])
        return torch.tensor([0.,1.,2.,8.,-1.]), [0,1,2], {'prompt_sha256':'fixed'}
    records = [{'example_id':'a'}, {'example_id':'b'}]
    result = run_records(tmp_path, identity, records, forward, ['A','B','C'])
    assert result['status'] == 'complete'
    before = (tmp_path/'manifest.json').read_bytes()
    run_records(tmp_path, identity, records, forward, ['A','B','C'])
    assert calls == ['a','b'] and (tmp_path/'manifest.json').read_bytes() == before
    rows = read_jsonl(tmp_path/'predictions.jsonl', verify=True)
    assert all(r['arm']==arm and r['task']==task and r['condition']==condition and r['seed']==29 for r in rows)
    assert all(not r['argmax_is_answer'] and sum(r['full_probs']) < .02 for r in rows)
    with pytest.raises(RuntimeContractError, match='different run identity'):
        run_records(tmp_path, dict(identity, checkpoint_sha256='different'), records, forward, ['A','B','C'])


def test_export_report_hash_required_before_loading(tmp_path):
    (tmp_path/'export_report.json').write_text('{}')
    with pytest.raises(ValueError, match='report bytes'):
        verify_export({'eval':dict(adapter_dir=str(tmp_path), export_report_sha256='changed')}, {})


def test_tiny_export_fresh_native_reload_evaluates_full_vocab(setup, tmp_path):
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration
    from test_interventions_trainer import fixture
    from test_interventions_export import SyntheticProcessorAssets
    from grounded_norm_sft.interventions.exporting import export_native_adapter
    from grounded_norm_sft.runtime.model import NativeForward
    from grounded_norm_sft.runtime.export import assert_native_source
    base = tmp_path/'base'
    setup[0].save_pretrained(base)
    trainer = fixture(setup, tmp_path/'training')
    trainer.run_update(0)
    destination = tmp_path/'export'
    export_native_adapter(trainer.model, destination, base_dir=base,
        processor=SyntheticProcessorAssets(), fixture_only=True, fixtures=dict(trainer.nl_in),
        identity={k:'cpu-fixture' for k in ('protocol','model','processor','template')})
    fresh = Qwen3_5ForConditionalGeneration.from_pretrained(base, local_files_only=True, attn_implementation='eager')
    fresh = PeftModel.from_pretrained(fresh, destination, local_files_only=True, is_trainable=False,
                                    autocast_adapter_dtype=False)
    assert not assert_native_source(fresh)['hooks']
    fresh.eval()
    from copy import deepcopy
    ser = deepcopy(trainer.nl_in['sample'])
    ser.model_inputs = {k:torch.as_tensor(v) for k,v in ser.model_inputs.items()}
    native = NativeForward(fresh, 'cpu')
    result = run_records(tmp_path/'eval', dict(arm='H-T',seed=17,task='normlens',condition='image'),
        [{'example_id':'sample'}], lambda rec:(native(ser,False),ser.answer_token_ids,ser.metadata()), ['A','B','C'])
    assert result['status'] == 'complete'


from test_interventions_reference import setup


def test_eval_has_dedicated_phase_and_no_resume_cli():
    from grounded_norm_sft.interventions.gates import PHASES
    from grounded_norm_sft.interventions.launch import PHASE_COMMAND
    from grounded_norm_sft.interventions.__main__ import main
    assert 'hybrid_eval' in PHASES and PHASE_COMMAND['hybrid_eval'] == 'eval'
    with pytest.raises(SystemExit) as exc:
        main(['eval'])
    assert exc.value.code == 2
