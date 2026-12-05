"""Synthetic first32 artifacts use the real write-once runtime finalize path."""
import copy
import importlib.util
import json
from pathlib import Path
import pytest
from grounded_norm_sft.data.egonormia import EgoItem
from grounded_norm_sft.hashing import sha256_file, sha256_text
from grounded_norm_sft.io_utils import write_once_json, ImmutableArtifactError
from grounded_norm_sft.runtime import ego as E
from grounded_norm_sft.runtime.ego_generation_diagnostic import CONDITIONS, TASKS, PROTOCOL, SCHEMA, protocol_document

spec = importlib.util.spec_from_file_location('generation_report', Path(__file__).resolve().parents[1] / 'scripts/report_ego_generation_diagnostic.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def fixture(tmp, mutate=None, arm='B0'):
    ids = [f'fake{i}' for i in range(400)]
    doc = {'ids': ids, 'diagnostic_ids': ids[:32]}
    sheets = {i: {'status': 'decode_failed' if i == ids[31] else 'ok', 'sheet_sha256': 'a'*64} for i in ids}
    items = {i: EgoItem(i, ('a','b','c','d','e'), ('a','b','c','d','e'), 0, frozenset({0}), None) for i in ids}
    ident = {k: 'x' for k in E.PAIRED_IDENTITY_KEYS}
    ident.update(phase='ego_eval', arm=arm, seed=17 if arm == 'B1' else None, cohort='full400', max_new_tokens=256)
    def gen(task, cap=256, concise=False):
        return dict(raw='[1]', raw_full='[1]<end>', token_ids=[1,99], gen_len=2, eos=True, eos_position=1,
                    native_eos_ids=[99], terminator_id=99, terminator_position=1, tokens_after_turn_end=0,
                    cap_hit=False, max_new_tokens=cap, prompt_sha256=sha256_text(task+str(concise)),
                    num_prompt_tokens=10, num_visual_tokens=0 if task.endswith('text_only') else 24, seconds=2.)
    controls = {i: dict(id=i, schema=E.PRED_SCHEMA, arm=arm, seed=ident['seed'], **{t:gen(t) for t in TASKS}) for i in ids}
    def run(path, identity, cohort, rows):
        r = E.EgoRun(path, identity, cohort, {ids[31]}, lambda i: rows[i], ())
        r.open(); r.run(); r.finalize({'native_generation_config': {'max_new_tokens': None, 'do_sample': False}})
        return path/'manifest.json', sha256_file(path/'manifest.json')
    primary, psha = run(tmp/'primary', ident, ids, controls)
    root=tmp/'comparison'
    diag={**ident, 'cohort':'diag32','diagnostic_protocol':PROTOCOL,'primary_manifest_sha256':psha,'protocol_manifest_sha256':'b'*64}
    bindings={i:{'sheet_sha256':'a'*64,'conditions':{c:{t:gen(t, concise=c==CONDITIONS[2])['prompt_sha256'] for t in TASKS} for c in CONDITIONS}} for i in ids[:31]}
    f={'protocol':protocol_document(),'identity':diag,'cohort_ids':ids[:32], 'prompt_bindings':bindings,
       'primary_receipt_sha256':sha256_file(primary.parent/'finalize_receipt_000.json'),
       'control_rows_sha256':{i:sha256_text(json.dumps(controls[i],sort_keys=True)) for i in ids[:31]}}
    for c in CONDITIONS:
        rows={i:dict(id=i,schema=SCHEMA,arm=arm,seed=ident['seed'],condition=c,reused=c==CONDITIONS[0],
                     results={t:gen(t,512 if c==CONDITIONS[1] else 256,c==CONDITIONS[2]) for t in TASKS},
                     original_prompt_sha256={t:gen(t)['prompt_sha256'] for t in TASKS}) for i in ids[:31]}
        if mutate: mutate(c, rows, f)
        run(root/c, {**diag,'condition':c},ids[:32],rows)
    write_once_json(root/'frozen_comparison.json',f)
    args=(root,sha256_file(root/'frozen_comparison.json'),primary,psha,doc,items,sheets,{'protocol_manifest_sha256':'b'*64})
    return args


@pytest.mark.parametrize('arm',['B0','B1'])
def test_complete_pipeline(tmp_path,arm):
    report, per=R.report_arm(*fixture(tmp_path,arm=arm))
    assert report['counts']['evaluated']==31
    assert len(per)==6
    assert report['new_generation_seconds']==248
    for c in CONDITIONS:
        for t in TASKS:
            s=report['conditions'][c][t]
            assert s['n_evaluated']==31 and s['sensible_iou']==1
            assert 'best_action_accuracy' not in s


@pytest.mark.parametrize('kind',['schema','reuse','control','prompt','denominator','cap'])
def test_semantic_corruption(tmp_path,kind):
    def corrupt(c,rows,f):
        if c!=CONDITIONS[0]: return
        r=rows['fake0']
        if kind=='schema': r['schema']='ego_pred_v1'
        if kind=='reuse': r['reused']=False
        if kind=='control': r['results']['sensible']['raw']='[2]'
        if kind=='prompt': f['prompt_bindings']['fake0']['conditions'][c]['sensible']='bad'
        if kind=='denominator': f['cohort_ids']=f['cohort_ids'][:-1]
        if kind=='cap': r['results']['sensible']['cap_hit']=True
    with pytest.raises(R.ReportError): R.report_arm(*fixture(tmp_path,corrupt))


def test_sidecar_corruption(tmp_path):
    args=fixture(tmp_path)
    p=args[0]/CONDITIONS[1]/'predictions.jsonl'
    p.write_text(p.read_text()+'\n')
    with pytest.raises((RuntimeError, ImmutableArtifactError)): R.report_arm(*args)


def test_missing_condition_refused(tmp_path):
    args=fixture(tmp_path)
    (args[0]/CONDITIONS[2]/'manifest.json').unlink()
    with pytest.raises(OSError): R.report_arm(*args)


def test_cli_writes_bound_report_once(tmp_path,monkeypatch):
    args=fixture(tmp_path/'data')
    root,fsha,primary,psha,doc,items,sheets,bound=args
    source=tmp_path/'source.json'
    source.write_text('{}')
    protocol=tmp_path/'protocol.json'
    write_once_json(protocol,protocol_document())
    # Synthetic source/ID loaders only; all run, item, receipt and sidecar verification stays real.
    import grounded_norm_sft.data.egonormia as data
    monkeypatch.setattr(E,'load_ids_manifest',lambda *a:doc)
    monkeypatch.setattr(E,'load_inputs',lambda *a:{})
    monkeypatch.setattr(E,'load_sheet_manifest',lambda *a:sheets)
    monkeypatch.setattr(data,'load_final_data_1853',lambda *a,**k:{'items':items})
    # Fixture identities are immutable: production-binding CLI itself is exercised via core
    # adapter supplying synthetic bindings, without weakening the verifier it invokes.
    original=R.report_arm
    monkeypatch.setattr(R,'report_arm',lambda *a:original(*a[:-1],bound))
    argv=['--ids-manifest',str(protocol),'--ids-sha256',sha256_file(protocol),
          '--source',str(source),'--source-sha256',sha256_file(source),
          '--sheet-manifest',str(protocol),'--sheet-sha256',sha256_file(protocol),
          '--protocol-manifest',str(protocol),'--protocol-sha256',sha256_file(protocol),
          '--out-dir',str(tmp_path/'report'),'--run',str(root),fsha,str(primary),psha]
    assert R.main(argv)==0
    report_path=tmp_path/'report/ego_generation_diagnostic_report.json'
    report=R.read_json(report_path,verify=True)
    assert set(report['arms'])=={'B0'}
    assert len(report['per_item_sha256'])==6
    assert R.main(argv)==2
