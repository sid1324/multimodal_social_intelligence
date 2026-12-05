from pathlib import Path
import tarfile,shutil,subprocess,time,json,traceback,os
R=Path('/content/srer-matched-v1');(R/'eval_profile_owner.lock').mkdir()
try:
 deadline=time.monotonic()+1200
 while not (R/'ACCEPTANCE_ATTEMPT2_COMPLETE.json').exists():
  if (R/'ACCEPTANCE_ATTEMPT2_FAILED.json').exists():raise RuntimeError('Acceptance failed; no scoring')
  if time.monotonic()>deadline:raise TimeoutError('Acceptance wait exceeded')
  time.sleep(5)
 E=R/'eval_profile';E.mkdir()
 with tarfile.open('/content/eval_profile_media.tar.gz','r:gz') as tar:tar.extractall(E,filter='data')
 shutil.copyfile('/content/eval_profile_worker.py',E/'worker.py');shutil.copyfile('/content/permutation_scoring.py',E/'permutation_scoring.py')
 env=dict(os.environ);assert env['LD_LIBRARY_PATH']=='/usr/lib64-nvidia';env['OMP_NUM_THREADS']='4'
 start=time.monotonic()
 with (R/'eval_profile.log').open('w') as log:
  p=subprocess.run([str(R/'runtime/bin/python'),'-u',str(E/'worker.py')],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=1200)
 (R/'eval_profile_exit.json').write_text(json.dumps({'exit':p.returncode,'elapsed':time.monotonic()-start,'scientific_training_started':False}))
except BaseException as e:
 (R/'eval_profile_failure.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()}));raise
