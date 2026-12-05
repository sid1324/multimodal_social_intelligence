"""Local CPU-only scoped AWS transfer inventory/config preparation; never launches."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT.parent
REMOTE=Path('/home/ubuntu/srer-study')
ARMS=('B1','H-T','H-R')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v): p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')

def main():
    lock_path=ROOT/'audit/transfer_three_arm_amendment.json'
    lock=json.loads(lock_path.read_text())
    snapshot=ROOT/'audit/aws_snapshots/20261124T0605Z/receipts.tar.gz'
    prefix='srer_expansion_20261123/runs/'
    with tarfile.open(snapshot) as archive:
        raw=archive.extractfile(prefix+'aws_acceptance_attempt3/native/summary.json').read()
        accepted=json.loads(raw)
        cfg=json.load(archive.extractfile(prefix+'aws_continuation_attempt3/train_B1.json'))
    accepted_sha=hashlib.sha256(raw).hexdigest()
    assert accepted_sha==cfg['native_acceptance']['sha256']
    assert accepted['hardware']['name']=='NVIDIA L40S'
    files={}; counts={}
    def add(path,role,expected=None):
        path=path.resolve(); rel=path.relative_to(WORK)
        digest=sha(path)
        if expected is not None and expected!=digest: raise ValueError('Changed input: '+str(path))
        key=str(rel)
        if key not in files:
            files[key]={'relative_path':key,'local_path':str(path),'remote_path':str(REMOTE/rel),
                        'sha256':digest,'bytes':path.stat().st_size,'role':role}
    for dataset,cohort in lock['cohorts'].items():
        inputs=ROOT/cohort['files']['inputs']['path']; add(inputs,'inference_inputs',cohort['files']['inputs']['sha256'])
        rows=[json.loads(s) for s in inputs.read_text().splitlines()]
        assert len(rows)==cohort['items']
        assert len({r['group_id'] for r in rows})==cohort['source_groups']
        for row in rows: add(WORK/row['sheet_path'],'frame_sheet',row['sheet_sha256'])
        counts[dataset]={'items':len(rows),'unique_sheets':len({r['sheet_path'] for r in rows})}
    for path in ('scripts/transfer_evaluate.py',): add(ROOT/path,'inference_wrapper')
    add(WORK/'final_study_20261120/scripts/videonorms_runtime.py','pinned_serializer',
        '16b4e0edbaef45becd356da75e6b1a8fea9f9ae93bfd6c0922ec79152bf68418')
    manifest={'status':'local_hashes_verified_not_uploaded','cohorts':counts,'files':list(files.values()),
        'total_bytes':sum(f['bytes'] for f in files.values()),'gold_in_upload':False,
        'protocol_amendment_sha256':sha(lock_path),'scope':'Exact frozen inference inputs, media and two wrappers only; no secrets, model, checkpoint, gold or unrelated files.'}
    put(ROOT/'audit/transfer_aws_staging_manifest.json',manifest)
    (ROOT/'audit/transfer_aws_files.txt').write_text(''.join(k+'\n' for k in files))
    configs=[]
    for dataset,cohort in lock['cohorts'].items():
        for arm in ARMS:
            matched=Path(cfg['output_root']); adapter=matched/'exports'/arm
            argv=['env','-u','LD_LIBRARY_PATH',str(REMOTE/'runtime/bin/python'),'-u',
                  str(REMOTE/'srer_expansion_20261123/scripts/transfer_evaluate.py'),
                  '--code-root',cfg['port_root'],'--model-dir',cfg['model_dir'],
                  '--processor-dir',cfg['processor_dir'],'--acceptance-summary',cfg['native_acceptance']['path'],
                  '--acceptance-sha256',accepted_sha,'--adapter-dir',str(adapter),
                  '--export-sha256','PENDING_VERIFIED_EXPORT_REPORT_SHA256','--training-run',str(matched/arm),
                  '--inputs',str(REMOTE/'srer_expansion_20261123'/cohort['files']['inputs']['path']),
                  '--inputs-sha256',cohort['files']['inputs']['sha256'],'--arm',arm,'--dataset',dataset,
                  '--max-seconds','PENDING_MEASURED_CELL_BUDGET',
                  '--output',str(REMOTE/'srer_expansion_20261123/runs/transfer_aws_attempt3'/dataset/arm)]
            configs.append({'arm':arm,'dataset':dataset,'argv':argv,'export_report_path':str(adapter/'export_report.json'),
                            'status':'not_launched_requires_completed_export_and_budget','expected_items':cohort['items']})
    put(ROOT/'audit/transfer_aws_launch_configs.json',{'cells':configs,'accepted_hardware':accepted['hardware'],
        'acceptance_summary_sha256':accepted_sha,'source_snapshot_sha256':sha(snapshot),
        'protocol_amendment_sha256':sha(lock_path),'automatic_stop_utc':'2026-11-24T16:18:58+00:00',
        'scientific_cutoff_utc':'2026-11-24T18:40:01+00:00','concurrency':1,
        'pending':['Actual successful all-three-arm exports','Measured evaluation duration; three-hour reserve is not timing evidence',
                   'Remote exact staging hash verification','Clean-env actual accepted-tier integration and budget admission']})
    print(json.dumps({'counts':counts,'files':len(files),'bytes':manifest['total_bytes'],'cells':len(configs),'acceptance_sha256':accepted_sha}))

if __name__=='__main__':main()
