"""Bounded read-only NCSA acceptance monitor; may cancel only its late pending array.
Never submits scientific training or creates another job.
"""
from pathlib import Path
import subprocess,json,time,datetime,hashlib
P=Path(__file__).resolve().parent;JOB='24666570';REMOTE='/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/mixed_random_order_v1';HOST='ssingh40@login.delta.ncsa.illinois.edu'
SSH=['ssh','-S','/tmp/mml-delta-fnyaa02a/control','-o','BatchMode=yes','-o','ConnectTimeout=10',HOST]
(P/'ncsa_collector.lock').mkdir()
cutoff=datetime.datetime.fromisoformat('2026-11-27T12:38:40+00:00')
start=time.monotonic()
while time.monotonic()-start<7200:
 got=subprocess.run(SSH+['sacct -X -n -P -j '+JOB+' --format=JobID,State,ExitCode'],text=True,capture_output=True,timeout=40)
 (P/'audit/ncsa_accept_sacct_latest.txt').write_text(got.stdout+got.stderr)
 rows=[x.split('|') for x in got.stdout.splitlines() if x]
 children=[r for r in rows if r[0] in [JOB+'_0',JOB+'_1']]
 if len(children)==2 and all(r[1].split('+')[0] not in ['PENDING','RUNNING','COMPLETING','CONFIGURING'] for r in children):break
 if datetime.datetime.now(datetime.timezone.utc)>cutoff:
  q=subprocess.run(SSH+['squeue -h -j '+JOB+' -o "%T"'],text=True,capture_output=True,timeout=40)
  if q.returncode==0 and q.stdout.strip() and all(x=='PENDING' for x in q.stdout.split()):
   stop=subprocess.run(SSH+['scancel '+JOB],text=True,capture_output=True,timeout=40)
   (P/'audit/ncsa_late_pending_cancel.json').write_text(json.dumps({'job_id':JOB,'returncode':stop.returncode,'stdout':stop.stdout,'stderr':stop.stderr,'reason':'Missed prospective latest technical start; no other jobs touched'},indent=2))
   break
 time.sleep(45)
archive=P/'ncsa_accept_receipts';archive.mkdir(exist_ok=True)
for arm in ['baseline','random']:
 for name in ['identity.json','initial_adapter.json','eta_zero_parity.json','receipt.json','update_0.json','update_1.json','update_2.json']:
  path=REMOTE+'/runs/accept_'+JOB+'_'+arm+'/'+name
  got=subprocess.run(SSH+['cat '+path],text=True,capture_output=True,timeout=40)
  if got.returncode==0:(archive/(arm+'_'+name)).write_text(got.stdout)
hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in archive.iterdir() if f.is_file()}
(P/'audit/ncsa_collector_finished.json').write_text(json.dumps({'job_id':JOB,'downloaded_metadata_sha256':hashes,'scientific_training_started':False,'does_not_assert_acceptance':True},indent=2))
