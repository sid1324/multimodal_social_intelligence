"""Fixed oracle diagnostic, NOT an annotation-free selector or new primary evaluation."""
import json,hashlib,subprocess,concurrent.futures
from pathlib import Path
import imageio_ffmpeg
from PIL import Image
P=Path(__file__).resolve().parent;S=P.parent;W=S.parent
read=lambda p:[json.loads(l) for l in p.read_text().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=read(S/'evidence_selector_v1/inputs32.jsonl')
intervals={r['id']:r for r in read(S/'evidence_selector_v1/temporal_coverage_diagnostic.jsonl')}
frames={r['clip_sha256']:r for r in json.loads((W/'final_study_20261120/audit/frame_manifest.json').read_text())}
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();out=P/'media';out.mkdir(exist_ok=True)
def schedule(duration,start,end,condition,identifier):
 if not 0<=start<=end<=duration:raise ValueError('Invalid interval')
 anchors=[(i+.5)*duration/4 for i in range(4)]
 width=end-start
 if condition=='random_window':
  u=int.from_bytes(hashlib.sha256(('temporal-window-v1|'+identifier).encode()).digest()[:8],'big')/2**64
  start=u*(duration-width);end=start+width
 elif condition!='oracle_event':raise ValueError(condition)
 # All eight slots retained, including possible duplicate instants, equally in both controls.
 return sorted(anchors+[start+(i+.5)*(end-start)/4 for i in range(4)])
def process(row):
 r=dict(row);i=intervals[r['id']];assert i['valid_interval']
 f=frames[r['source_clip_sha256']];video=W/'final_study_20261120/data/media'/f['clip_path']
 assert sha(video)==f['clip_sha256'];assert sha(W/r['sheet_path'])==r['sheet_sha256']
 r['views']={'uniform8':{'sheet_path':r['sheet_path'],'sha256':r['sheet_sha256'],'frame_times':f['frame_times_seconds']}}
 for condition in ('oracle_event','random_window'):
  times=schedule(f['duration_seconds'],i['start'],i['end'],condition,r['id']);sheet=Image.new('RGB',(1024,512))
  for index,time in enumerate(times):
   b=subprocess.run([ffmpeg,'-v','error','-ss',f'{time:.6f}','-i',str(video),'-frames:v','1','-vf','scale=256:256:force_original_aspect_ratio=decrease,pad=256:256:(ow-iw)/2:(oh-ih)/2','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True,timeout=45).stdout
   if len(b)!=256*256*3:raise ValueError('Missing decoded frame')
   sheet.paste(Image.frombytes('RGB',(256,256),b),((index%4)*256,(index//4)*256))
  dest=out/(r['id']+'_'+condition+'.jpg');sheet.save(dest,quality=95)
  r['views'][condition]={'sheet_path':str(dest.relative_to(W)),'sha256':sha(dest),'frame_times':times}
 print('PREPARED',r['id'],flush=True)
 return r
if __name__=='__main__':
 if (P/'inputs.jsonl').exists():raise RuntimeError('Existing frozen prepared inputs; inspect rather than overwrite')
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(process,rows))
 (P/'inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in result))
 (P/'protocol.json').write_text(json.dumps({'status':'prospective oracle diagnostic; no trained selector','ids':[r['id'] for r in rows],'arms':['B1','H-T','H-R'],'conditions':['uniform8','oracle_event','random_window'],'design':'Uniform8 original vs4global+4within annotated event vs4global+4within seeded random window of same duration; chronological8frames and512visualtokens matched','oracle_warning':'Event timestamps are privileged annotation. Oracle branch is diagnostic only; random-window width also uses annotation. Neither is deployable inference. No evidence prose or labels enter prompts.','endpoint':'conditional binary NLL lower better; accuracy secondary','contrasts':'Within each arm oracle-minus-uniform and oracle-minus-random; six exploratory contrasts, source-unit paired99.1667percent bootstrap intervals; do not mix prior hardware outcomes','fixed_cohort':'32 previously exposed items, one per source group;5had zero original midpoint frames inside event. No outcome-selected expansion.','source_inputs_sha256':sha(S/'evidence_selector_v1/inputs32.jsonl'),'inputs_sha256':sha(P/'inputs.jsonl'),'decoder_ffmpeg_sha256':sha(Path(ffmpeg))},indent=2)+'\n')
