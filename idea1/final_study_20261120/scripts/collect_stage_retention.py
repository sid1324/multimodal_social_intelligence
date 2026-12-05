"""Descriptive seed43 reconstructed528-to-final750 retention; never primary H1."""
import argparse
import json
from pathlib import Path
from collect_retention_results import load_cell, METRICS, sha

ROOT=Path(__file__).resolve().parents[1]
PROFILE='f257f6d4b9b04ef502f03723389f1e1d6c858e0c864ba32ad3a84561ac4df3f4'
CHECKPOINTS={528:'5946e1a0f058756f9b7b03f69ba7d48b736b7878db9c074ce1404b996cb5e939',750:'d56c3a2a9f4a2ed0263181f9364d034abec9ccbbf8a151c0b642e8f21a48d754'}
TRAINING='aac71a2a7f9e8083fb17efae980cf6d38b63bd21130cf32b7030a8a4e9216a07'
CODES={'evaluate_stage_retention.py':'23647d897eb2e8af532588453f0b56c5b65379e32e800b1ca62619e7a2efc7ff','stage_retention_contract.py':'0e4b0c65ad5456fd972993900c31aa4e3d709372f0b41cb5e5a9fa7e1fe7e31b','score_retention.py':'52eb9d07d3e171e5eaddbed233f1ae2ccdf4525cb5e6a208465b9c0b28c9a6b3'}

def check_identity(identity,stage):
    expected=dict(arm='curriculum',seed=43,profile_sha256=PROFILE,code=CODES,
        checkpoint_update=stage,checkpoint_sha256=CHECKPOINTS[stage],training_receipt_sha256=TRAINING,
        stage='reconstructed528' if stage==528 else 'original_final750')
    if any(identity.get(k)!=v for k,v in expected.items()):
        raise ValueError('Wrong fixed stage, checkpoint, original training receipt or runtime')
    if stage==528 and (identity.get('original_tensor_identity_proven') is not False or
            identity.get('source_checkpoint_sha256')!='05a98270843d4504d4d22f020faacddeeb58923ae441d0038db9288e40996436' or
            identity.get('replay_receipt_sha256')!='c3ca07efe5bf4e51d920853a43504ab3cfb74f23f00f2f60d9911b3580e27b6c'):
        raise ValueError('Reconstructed-stage provenance mismatch')

def collect(runs):
    models={};shared=None
    for stage in (528,750):
        score,prompts,receipt=load_cell(runs/f'colab_stage_retention_curriculum43_{stage}_v1','curriculum',43)
        check_identity(receipt['identity'],stage)
        if shared is not None and prompts!=shared:raise ValueError('Paired native prompts differ')
        shared=prompts;models[str(stage)]=dict(score=score,receipt=receipt)
    comparisons={task:{metric:models['750']['score']['tasks'][task][metric]-models['528']['score']['tasks'][task][metric]
        for metric in METRICS} for task in ('normbank','normlens')}
    return dict(status='complete_single_seed_descriptive',contrast='final750 minus reconstructed528',
        scope='Stage-specific point differences only; no bootstrap or confirmatory significance claim. Positive NLL difference indicates worse retention after the video block in this seed; reconstruction and lack of matched alternate-order control limit causality.',
        original_stage_tensor_identity_proven=False,models=models,comparisons=comparisons)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--runs-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    result=collect(args.runs_root)
    with args.output.open('x') as f:json.dump(result,f,indent=2)
