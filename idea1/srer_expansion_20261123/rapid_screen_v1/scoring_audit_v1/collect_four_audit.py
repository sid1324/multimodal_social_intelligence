"""Local-only completion analysis. Never submits inference or changes recipes."""
from pathlib import Path
import json,time,subprocess,sys
F=Path(__file__).resolve().parent;R=F.parent
(F/'four_audit_collector.lock').mkdir()
end=time.monotonic()+1800
while time.monotonic()<end:
 receipts=[R/n/'analysis_exit.json' for n in ['targeted_full_b_v1','mixed_full_b_v1_attempt2']]
 if all(p.exists() for p in receipts):
  assert all(json.loads(p.read_text())['exit_code']==0 for p in receipts)
  with (F/'all_four_analysis.log').open('w') as log:
   p=subprocess.run([sys.executable,str(F/'audit_all_four.py')],stdout=log,stderr=subprocess.STDOUT,timeout=180)
  (F/'all_four_analysis_exit.json').write_text(json.dumps({'exit_code':p.returncode}))
  raise SystemExit(p.returncode)
 time.sleep(15)
raise SystemExit('Timed out waiting for complete admitted audit; no compute submitted')
