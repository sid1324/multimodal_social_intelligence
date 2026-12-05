"""Fixed source-disjoint cohort media preparation; no labels or model outcomes."""
from pathlib import Path
import json,hashlib,importlib.util,tempfile,urllib.request,ssl,shutil,concurrent.futures,threading,os,time,subprocess,shlex
S=Path(__file__).resolve().parents[1];W=S.parent;O=S/'ego_source_disjoint_v1';OUT=O/'sheets';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('existing_media',W/'final_study_20261120/scripts/prepare_ego_media.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
inv=json.loads(json.dumps({**m.decoder_inventory(),'Pillow':m.PIL.__version__,'platform':m.platform.platform(),'machine':m.platform.machine(),'thread_count':1}))
expected=json.loads((W/'final_study_20261120/audit/ego_media_manifest.json').read_text())['decoder'];expected.pop('matches_historical_pin',None)
assert inv==expected,(inv,expected)
receipt=json.loads((O/'media_receipt.json').read_text());assert len(receipt)==1026
lock=O/'media_worker_v2.lock'
try:lock.mkdir()
except FileExistsError:raise SystemExit('Existing media owner; inspect before recovery')
(O/'media_owner_v2.json').write_text(json.dumps({'pid':os.getpid(),'started_unix':time.time()}))
def one(r):
 eid=r['id'];png=OUT/(eid+'.png');rec=OUT/(eid+'.json')
 if rec.exists():
  v=json.loads(rec.read_text());assert v['source_sha256']==r['expected_sha256'] and v['decoder']==inv
  remote='/scratch/bjuv/ssingh40/mml_final_20261120/'+v['sheet_path']
  observed=subprocess.check_output(['ssh','-S','/tmp/mml-delta-fnyaa02a/control','-o','BatchMode=yes','ssingh40@login.delta.ncsa.illinois.edu','sha256sum '+shlex.quote(remote)],text=True,timeout=45).split()[0]
  assert observed==v['sheet_sha256'];return v
 if shutil.disk_usage(O).free<200_000_000+2*r['expected_size']:raise ValueError('Insufficient free disk')
 with tempfile.TemporaryDirectory(prefix='ego_',dir=O) as td:
  p=Path(td)/'video_prev.mp4';url='https://huggingface.co/datasets/open-social-world/EgoNormia/resolve/2937df7fa96d8515417e7b5122fbf8eaeeaeee86/'+r['path']
  with urllib.request.urlopen(url,timeout=90,context=ssl.create_default_context(cafile=m.certifi.where())) as response,p.open('wb') as f:shutil.copyfileobj(response,f,1024*1024)
  assert p.stat().st_size==r['expected_size'] and m.sha(p)==r['expected_sha256'],'Pinned media mismatch'
  frames,indices,count=m.decode(p);sheet=m.build_sheet(frames);sheet.save(png,format='PNG')
  v={'id':eid,'group_id':r['group_id'],'source_sha256':r['expected_sha256'],'source_bytes':r['expected_size'],'source_revision':'2937df7fa96d8515417e7b5122fbf8eaeeaeee86','protocol':'ego_source_disjoint_v1_same_decoder_sheet_rules','frame_indices':indices,'total_frames':count,'frame_rgb_sha256':[m.rgb_identity_hash(f.width,f.height,f.tobytes()) for f in frames],'sheet_path':str(png.relative_to(W)),'sheet_sha256':m.sha(png),'sheet_rgb_sha256':m.rgb_identity_hash(sheet.width,sheet.height,sheet.tobytes()),'decoder':inv}
  remote='/scratch/bjuv/ssingh40/mml_final_20261120/'+str(png.relative_to(W))
  subprocess.run(['scp','-o','ControlPath=/tmp/mml-delta-fnyaa02a/control','-o','BatchMode=yes',str(png),'ssingh40@login.delta.ncsa.illinois.edu:'+remote],check=True,timeout=90)
  observed=subprocess.check_output(['ssh','-S','/tmp/mml-delta-fnyaa02a/control','-o','BatchMode=yes','ssingh40@login.delta.ncsa.illinois.edu','sha256sum '+shlex.quote(remote)],text=True,timeout=45).split()[0]
  assert observed==v['sheet_sha256'],'Remote sheet checksum mismatch'
  v['remote_verified']=True;rec.write_text(json.dumps(v,indent=2)+'\n');png.unlink();return v
results=[]
try:
 for entry in receipt:
  v=one(entry)
  results.append(v);(O/'media_progress.json').write_text(json.dumps({'verified':len(results),'expected':1026,'status':'incomplete'}));print(len(results),v['id'],flush=True)
 assert len(results)==1026
 (O/'media_manifest.json').write_text(json.dumps({'status':'complete','entries':results,'decoder':inv},indent=2)+'\n');(O/'MEDIA_COMPLETE').write_text(m.sha(O/'media_manifest.json')+'\n')
except Exception as e:
 (O/'media_failure_v2.json').write_text(json.dumps({'error':repr(e),'verified_count':len(list(OUT.glob('*.json')))},indent=2)+'\n');raise
