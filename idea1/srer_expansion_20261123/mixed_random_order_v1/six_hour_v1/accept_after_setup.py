from pathlib import Path
import time,subprocess,os,shutil,json,hashlib
r=Path('/content/srer-matched-v1');(r/'a100_controller.lock').mkdir()
try:
 deadline=time.monotonic()+1500
 names=['train_matched_colab_v1.py','input_scan_reference.json','accept_supervisor_v2.py']
 while not ((r/'SETUP_COMPLETE.json').exists() and all((Path('/content')/x).exists() for x in names)):
  if (r/'SETUP_FAILED.json').exists():raise RuntimeError('Setup failed')
  if time.monotonic()>deadline:raise TimeoutError('Input/setup deadline exceeded')
  time.sleep(5)
 for x in names[:2]:shutil.copy2(Path('/content')/x,r/'payload'/x)
 env=dict(os.environ,LD_LIBRARY_PATH='/usr/lib64-nvidia')
 with (r/'a100_acceptance.log').open('w') as log:
  q=subprocess.run(['python','/content/accept_supervisor_v2.py'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1500)
 (r/'a100_controller_exit.json').write_text(json.dumps({'exit':q.returncode,'scientific_training_started':False}))
except BaseException as e:
 (r/'a100_controller_failure.json').write_text(json.dumps({'error':repr(e)}));raise
