"""Bounded completion/report handoff. Never treats missing cells as negative scores."""
import json,subprocess,time,sys,html,hashlib,tarfile,os
from pathlib import Path
from datetime import datetime,timezone
from paired_parallel_run_v2 import S,O,sha,save,job_state,ACTIVE
E=O/'evaluation'

def render(result,states,error):
 now=datetime.now(timezone.utc).isoformat()
 out=S/'output/paired_extension';out.mkdir(parents=True,exist_ok=True)
 title='Paired visual grounding for social norm reasoning: an exploratory SRER extension'
 parts=[title,'Generated '+now,'ABSTRACT',
 'We investigated whether a training-only visual contrast term improves the original social-norm regularizer (SRER). The fixed comparison includes a clean baseline, original targeted SRER, targeted SRER plus the paired term, and random-support SRER plus the paired term. All four roles use one seed, the same accepted A100 tier, 261 optimizer updates, three epochs and original development checkpoint selection. These evaluation cohorts were previously exposed; this experiment is exploratory, not independent confirmation.',
 'METHOD',
 'The original SRER operator and eta=0.5 remain fixed. The added term uses 74 exact-same-action, different-image training pairs involving 103 training examples and different unique label modes. Let d=q_A-q_B denote the difference between the soft label distributions and z_A,z_B the clean-image answer logits. The auxiliary is softplus(-d dot (logsoftmax(z_A)-logsoftmax(z_B))). Its fixed weight is0.1. All eligible neighbors are averaged within each original scheduled example and optimizer window. No extra optimizer updates, test-driven weight search or outcome-based pair selection is permitted.',
 'TECHNICAL VALIDATION',
 'Native checks established finite nonzero gradients, exact agreement between joint and sequential paired gradients, and exact checkpoint/optimizer replay on a disposable update. Full integration profiles covered complete original-plus-auxiliary updates, longest original and paired inputs, highest pair-degree windows and the full development set. These are implementation checks, not efficacy evidence. A pending launch with a shared receipt-file hazard was cancelled before starting; the isolated replacement preserves scientific source and writes per-role receipts. Earlier failed attempts remain archived.',
 'EVALUATION',
 'Fixed cohorts: NormLens291 examples/253 source groups, VideoNorms542/32 groups, and the additional EgoNormia1026/727 groups. NormLens uses conditional vote NLL; VideoNorms uses conditional binary NLL; EgoNormia uses original sensible-set IoU and parser, retaining invalid generations. Targeted-plus-pair is compared against each of the other three roles on each dataset. All nine contrasts use paired source-cluster bootstrap with40,000 resamples, seed20261125 and99.4444% two-sided intervals (Bonferroni family alpha0.05). Checkpoints are selected only with the original full development criterion. No pooling with prior L40S training/evaluation.',
 'RESULTS']
 if result:
  for dataset,data in result['datasets'].items():
   parts.append(dataset+' means: '+', '.join(r+'='+format(v,'.6f') for r,v in data['means'].items()))
   for name,c in data['contrasts'].items():parts.append(name+': difference '+format(c['difference'],'.6f')+', adjusted CI ['+', '.join(format(x,'.6f') for x in c['family_adjusted_ci'])+']; '+c['direction']+' is better.')
  favorable=sum(c['favorable_interval_excludes_zero'] for d in result['datasets'].values() for c in d['contrasts'].values())
  parts.append(str(favorable)+' of nine prespecified exploratory intervals exclude zero in the favorable direction. Every contrast is reported, including unfavorable and uncertain estimates.')
 else:
  parts.append('The full fixed comparison is incomplete. No partial efficacy analysis was substituted for it. Cell completion counts and failure records accompany this report. Incompleteness is not evidence that the method has no effect.')
  if error:parts.append('Analysis/admission blocker: '+error)
 parts+=['CONTEXT FROM THE PREVIOUS FIXED STUDY',
 'The original targeted SRER had a positive development result but did not establish superiority on the original NormLens291 or VideoNorms542 tests. On the additional Ego1026 cohort, H-T minus B1 IoU was+0.040042 with conservative99.375% interval[0.020607,0.060766]. H-T minus random-support H-R was-0.005117 with interval[-0.019059,0.008699]. Thus a baseline gain was observed, but a targeting advantage was not established. The follow-up cohort was source-disjoint from the earlier400 examples, but prior annotation exposure and its follow-up motivation must be disclosed.',
 'DIAGNOSTIC INTERPRETATION',
 'All original models were image-sensitive in the fixed32-development-item visual diagnostic: mismatched and blank images increased loss under original-image labels. This does not support complete image blindness. Original-image labels are not counterfactual ground truth. Strength-matching diagnostics also did not demonstrate consistent targeting benefit; they motivate controlled investigation rather than a guaranteed repair.',
 'RELATED WORK AND NOVELTY',
 'Generic visual contrastive preference objectives are established. S-VCO (ACL2025; https://aclanthology.org/2025.acl-long.1462/) and JoMPO (FindingsEACL2026; https://aclanthology.org/2026.findings-eacl.5/) are relevant prior art. The present soft-vote same-action auxiliary combined with SRER is an exploratory adaptation. This study does not establish its novelty over all prior work. No successful Claude review was obtained in this window because the CLI was logged out.',
 'PUBLICATION ASSESSMENT',
 'GO for a transparent empirical manuscript reporting the fixed comparison, implementation checks, failures and limitations. NO-GO for claiming an established novel, generally superior targeting method on this evidence alone. Even favorable new intervals concern previously exposed test cohorts and one training seed. Independent source-disjoint validation that was not used to motivate or revise the method is still required for a stronger efficacy claim; multiple seeds would address a separate source of uncertainty.',
 'RESOURCE AND REPRODUCIBILITY NOTES',
 'The AWS study instance was verified stopped earlier; subsequently all browser sessions expired. No AWS restart or new AWS spending occurred in this window. Only authorized NCSA study jobs were used. Unrelated jobs were left untouched. Training, profile, export, inference identity, hash manifests and failed-attempt receipts are retained. Current resource accounting states: '+json.dumps(states,sort_keys=True),
 'LIMITATIONS',
 'Single seed; exposed evaluation cohorts; only32 VideoNorms source groups; frame-sheet visual representation; no claim of seed robustness, independent confirmation, universal improvement or publication acceptance. Missing cells and implementation failures must not be omitted or converted into scores.']
 (out/'paper_draft.txt').write_text('\n\n'.join(parts)+'\n')
 sections=[]
 for i,p in enumerate(parts):
  if i==0:sections.append('<h1>'+html.escape(p)+'</h1>')
  elif p.isupper():sections.append('<h2>'+html.escape(p)+'</h2>')
  else:sections.append('<p>'+html.escape(p)+'</p>')
 (out/'paper_draft.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>'+title+'</title><style>body{max-width:850px;margin:40px auto;font:16px/1.55 Georgia,serif;color:#18222d}h1{font-size:29px}h2{font:700 18px Arial;margin-top:28px}p{overflow-wrap:anywhere}@media print{body{margin:18mm;font-size:11pt}h2{break-after:avoid}}</style></head><body>'+''.join(sections)+'</body></html>')
 save(out/'delivery.json',{'generated_utc':now,'complete_fixed_evaluation':bool(result),'analysis_error':error,'states':states,'files':{p.name:sha(p) for p in [out/'paper_draft.txt',out/'paper_draft.html']}})
 return out

def main():
 (O/'finalizer.lock').mkdir();save(O/'finalizer_owner.json',{'pid':os.getpid(),'script_sha256':sha(__file__)})
 cutoff=datetime(2026,11,25,16,42,27,tzinfo=timezone.utc).timestamp()
 while not (E/'INFERENCE_COMPLETE.json').exists() and time.time()<cutoff:time.sleep(30)
 states={}
 for root in [O,E]:
  p=root/'active_wave.json'
  if p.exists():
   job=json.loads(p.read_text())['job'];state=job_state(job)
   if state and state[1] in ACTIVE and time.time()>=cutoff:
    subprocess.run(['scancel',job],check=True)
    for _ in range(24):
     time.sleep(5);state=job_state(job)
     if state and state[1] not in ACTIVE:break
   states[job]=state
 result=None;error=None
 if (E/'INFERENCE_COMPLETE.json').exists():
  r=subprocess.run([sys.executable,str(S/'scripts/analyze_paired_extension.py')],capture_output=True,text=True,timeout=1800)
  save(E/'analysis_execution.json',{'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
  if r.returncode==0:result=json.loads((E/'analysis/results.json').read_text())
  else:error=r.stderr[-6000:]
 else:error='Fixed cutoff reached before all44 cells were complete.'
 out=render(result,states,error)
 # Compact selected exports are portable; full optimizer checkpoints remain preserved in runs.
 archive=O/'report_and_evaluation.tar.gz'
 with tarfile.open(archive,'x:gz') as t:
  for p in [E,out]:t.add(p,arcname=str(p.relative_to(S.parent)))
  if (O/'runs').exists():
   for p in (O/'runs').glob('*/exports'):
    t.add(p,arcname=str(p.relative_to(S.parent)))
  for p in ['plan.json','prospective_budget.json','TRAINING_COMPLETE.json','CONTROLLER_FAILED.json','predecessors.json']:
   if (O/p).exists():t.add(O/p,arcname=str((O/p).relative_to(S.parent)))
 save(O/'REPORT_COMPLETE.json',{'archive_sha256':sha(archive),'report':str(out),'full_fixed_evaluation':bool(result),'resource_states':states,'error':error})
if __name__=='__main__':main()
