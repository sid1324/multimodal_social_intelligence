"""Bounded scheduling assistance; moves only a recorded pending study job."""
import json,subprocess,time,os,re
from pathlib import Path
from datetime import datetime,timezone
from paired_parallel_run_v2 import S,O,save
E=O/'evaluation';cutoff=datetime(2026,11,25,16,42,27,tzinfo=timezone.utc).timestamp()
def main():
 (O/'queue_watch.lock').mkdir();save(O/'queue_watch_owner.json',{'pid':os.getpid()});seen=set()
 while time.time()<cutoff:
  for root in [O,E]:
   p=root/'active_wave.json'
   if not p.exists():continue
   job=json.loads(p.read_text())['job']
   if job in seen:continue
   row=subprocess.check_output(['squeue','-h','-j',job,'-o','%T|%P|%S|%D|%C'],text=True).strip()
   if not row:continue
   fields=row.split('|')
   if fields[0]!='PENDING' or fields[1]!='gpuA100x4-interactive':continue
   if fields[2] not in ['N/A','Unknown']:
    current=time.mktime(datetime.fromisoformat(fields[2]).timetuple())
    if current-time.time()<900:continue
   else:current=float('inf')
   task=json.loads(p.read_text());n=len(task.get('tasks',task.get('roles',[])))
   cmd=['sbatch','--test-only','--account=bjyy-delta-gpu','--partition=gpuA100x8-interactive','--nodes=1','--ntasks='+str(n),'--ntasks-per-node='+str(n),'--gpus-per-task=1','--cpus-per-task=4','--mem=240G','--time=01:00:00','--wrap=true']
   r=subprocess.run(cmd,capture_output=True,text=True,timeout=60);text=r.stdout+r.stderr
   m=re.search(r'to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',text)
   if r.returncode==0 and m and time.mktime(datetime.fromisoformat(m[1]).timetuple())+60<current:
    still=subprocess.check_output(['squeue','-h','-j',job,'-o','%T|%P'],text=True).strip()
    if still=='PENDING|gpuA100x4-interactive':
     change=subprocess.run(['scontrol','update','JobId='+job,'Partition=gpuA100x8-interactive'],capture_output=True,text=True)
     save(O/'queue_moves'/(job+'.json'),{'job':job,'before':row,'test_only_receipt':text,'returncode':change.returncode,'stdout':change.stdout,'stderr':change.stderr,'utc':datetime.now(timezone.utc).isoformat(),'scientific_settings_changed':False});seen.add(job)
  if (E/'INFERENCE_COMPLETE.json').exists():return
  time.sleep(60)
if __name__=='__main__':main()
