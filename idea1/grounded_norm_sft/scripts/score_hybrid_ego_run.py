#!/usr/bin/env python3
"""Score one explicitly bound hybrid full400 Ego run, using unchanged Ego metrics.

No baseline relabeling or cross-arm contrast is inferred. Optional registered
first32 diagnostics reuse the actual primary. Outputs are create-only.
"""
import argparse
from pathlib import Path
import score_ego_run as baseline


def score(a):
    from grounded_norm_sft.hashing import sha256_file
    from grounded_norm_sft.io_utils import write_once_json,write_once_jsonl
    from grounded_norm_sft.runtime import ego as E
    from grounded_norm_sft.data.egonormia import load_final_data_1853,locked_subset
    from grounded_norm_sft.metrics.ego import score_arm,all_nonempty_control,evaluated_ids
    from grounded_norm_sft.report_provenance import validate_hybrid_ego_identity,require
    man,rows=E.load_run_rows(a.manifest,a.manifest_sha256)
    ident=man['identity']
    validate_hybrid_ego_identity(ident,export_report=a.export_report)
    for path,key in ((a.transfer_seal,'transfer_seal_sha256'),(a.training_seal,'seal_a_sha256'),
                     (a.seal_b,'seal_b_sha256'),(a.operator_plan,'operator_plan_sha256')):
        require(sha256_file(path)==ident[key], 'hybrid Ego bound seal/plan bytes mismatch: '+key)
    require(ident['transfer_seal_sha256']=='df7d8e7ef392c0d5c622e32a47e79ca765a82e46242a0743e19bf1a03b0d2bd6',
            'prospective hybrid Ego transfer seal required')
    require(sha256_file(a.source)==ident['source_sha256'],'Ego source bytes mismatch')
    ids_doc=E.load_ids_manifest(a.ids_manifest,ident['ids_manifest_sha256'])
    src=load_final_data_1853(a.source,verify_pin=True)
    ids=list(ids_doc['ids'])
    require(locked_subset(sorted(src['items']))==ids,'Ego locked cohort mismatch')
    sheets=E.load_sheet_manifest(a.sheet_manifest,ident['sheet_manifest_sha256'],ids)
    failed=sorted(i for i in ids if sheets[i]['status']=='decode_failed')
    require(ident.get('cohort')=='full400' and man.get('complete') is True and man.get('failed')==0 and
            man.get('cohort_ids')==ids and man.get('decode_failed')==failed,
            'complete frozen full400 primary required; partial/profile runs refused')
    arm=ident['arm']
    require(all(r.get('schema')==E.PRED_SCHEMA and r.get('arm')==arm and
                type(r.get('seed')) is int and r['seed']==ident['seed'] for r in rows),
            'Ego prediction arm/seed/schema mismatch')
    text=Path(a.transfer_seal).read_text()
    require(all(ident[k] in text for k in ('source_sha256','ids_manifest_sha256',
             'sheet_manifest_sha256','pins_sha256')),'transfer seal does not bind actual Ego inputs/pins')
    evaluated=evaluated_ids(ids,set(failed));items=src['items']
    native=score_arm(items,rows,evaluated,arm,task='sensible')
    text_only=score_arm(items,rows,evaluated,arm,task='sensible_text_only')
    report=dict(schema='gn_hybrid_ego_score_report_v1',status='complete',identity=ident,
        exposure=baseline.EXPOSURE,primary_note=baseline.PRIMARY_NOTE,
        run_manifest_sha256=a.manifest_sha256,
        counts=dict(frozen=len(ids),decode_failed_common=len(failed),evaluated=len(evaluated),decode_failed_ids=failed),
        arm=native['summary'],controls=dict(text_only_sensible=text_only['summary'],
        all_nonempty_actions_iou=all_nonempty_control(items,evaluated)),diagnostics={})
    if bool(a.diag_manifest)!=bool(a.diag_sha256):
        raise ValueError('diagnostic requires path and SHA256')
    if a.diag_manifest:
        diag,_=E.load_run_rows(a.diag_manifest,a.diag_sha256)
        keys=('schema','transfer_seal_sha256','seal_b_sha256','operator_plan_sha256',
              'trained_source_snapshot_sha256','export_consumer','eval_consumer','adapter_config_sha256',
              'checkpoint_sha256','loaded_adapter_verification','model_pins')
        require(all(diag['identity'].get(k)==ident[k] for k in keys),'hybrid Ego diagnostic lineage mismatch')
        report['diagnostics']=baseline._diagnostics(arm,(a.diag_manifest,a.diag_sha256),man,
            a.manifest_sha256,rows,ids_doc,sheets,items,native['per_item'])
    else:
        report['diagnostic_limitation']='Registered first32 format/position diagnostics unavailable.'
    report['scorer_sha256']=sha256_file(__file__)
    return baseline.write_outputs(Path(a.out_dir),report,
        {arm+'_sensible':native['per_item'],arm+'_sensible_text_only':text_only['per_item']},
        write_once_json,write_once_jsonl)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest','manifest-sha256','export-report','transfer-seal','training-seal','seal-b',
                 'operator-plan','source','ids-manifest','sheet-manifest','out-dir'):
        p.add_argument('--'+flag,required=True)
    for flag in ('diag-manifest','diag-sha256'):
        p.add_argument('--'+flag)
    a=p.parse_args()
    try:
        score(a)
    except (ValueError,RuntimeError,KeyError,OSError) as exc:
        p.exit(2,'refused: '+str(exc)+'\n')


if __name__=='__main__':
    main()
