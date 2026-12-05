"""CPU-only, source-pinned frame preparation. No labels or GPU calls."""
import json,hashlib,sys,tempfile,urllib.request,ssl,shutil
from pathlib import Path
import av,PIL,certifi
from PIL import Image
F=Path(__file__).resolve().parent;R=F.parent;S=R.parent;W=S.parent
sys.path.insert(0,str(W/'multimodal_social_intelligence/grounded_norm_sft/src'))
from grounded_norm_sft.data.egonormia import frame_indices,build_sheet
assert av.__version__=='18.1.0' and PIL.__version__=='13.0.0'
ids=json.loads((F/'design.json').read_text())['ids'];entries={r['id']:r for r in json.loads((S/'ego_source_disjoint_v1/media_receipt.json').read_text())}
original={r['id']:r for r in map(json.loads,(S/'completion_control_v1/payload/inputs.jsonl').read_text().splitlines())}
(F/'prepare.lock').mkdir();out=F/'media';out.mkdir(exist_ok=True);records=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sheet(frames,cols,rows):
 canvas=Image.new('RGB',(1024,512),(0,0,0));tw,th=1024//cols,512//rows
 for k,im in enumerate(frames):
  scale=min(tw/im.width,th/im.height);sz=(max(1,int(im.width*scale+.5)),max(1,int(im.height*scale+.5)))
  tile=im.resize(sz,Image.Resampling.LANCZOS);canvas.paste(tile,((k%cols)*tw+(tw-sz[0])//2,(k//cols)*th+(th-sz[1])//2))
 return canvas
for eid in ids:
 e=entries[eid]
 if shutil.disk_usage(F).free<250_000_000+2*e['expected_size']:raise RuntimeError('Disk guard')
 with tempfile.TemporaryDirectory(dir=F,prefix='clip_') as td:
  clip=Path(td)/'pre.mp4';url='https://huggingface.co/datasets/open-social-world/EgoNormia/resolve/2937df7fa96d8515417e7b5122fbf8eaeeaeee86/'+e['path']
  with urllib.request.urlopen(url,context=ssl.create_default_context(cafile=certifi.where()),timeout=90) as response,clip.open('wb') as dest:shutil.copyfileobj(response,dest,1024*1024)
  assert clip.stat().st_size==e['expected_size'] and sha(clip)==e['expected_sha256']
  with av.open(str(clip)) as container:
   container.streams.video[0].codec_context.thread_count=1;n=sum(1 for _ in container.decode(video=0))
  if not n:raise ValueError('No frames')
  schedules={'uniform8':frame_indices(n,8),'uniform16':frame_indices(n,16),'uniform32':frame_indices(n,32)}
  for j,offset in enumerate([.125,.375,.625,.875]):schedules['offset'+str(j)]=[min(n-1,int((k+offset)*n/8)) for k in range(8)]
  needed=set(i for v in schedules.values() for i in v);frames={}
  with av.open(str(clip)) as container:
   container.streams.video[0].codec_context.thread_count=1
   for i,frame in enumerate(container.decode(video=0)):
    if i in needed:frames[i]=frame.to_image().convert('RGB')
  r={'id':eid,'group_id':e['group_id'],'source_sha256':e['expected_sha256'],'total_frames':n,'variants':{}}
  for name,indices in schedules.items():
   selected=[frames[i] for i in indices];image=build_sheet(selected) if len(selected)==8 else sheet(selected,4 if len(selected)==16 else 8,4)
   dest=out/(eid+'_'+name+'.png');image.save(dest,format='PNG');digest=sha(dest)
   if name=='uniform8' and digest!=original[eid]['sheet_sha256']:raise ValueError('Rebuilt baseline differs: '+eid)
   r['variants'][name]={'path':str(dest.relative_to(F)),'sha256':digest,'indices':indices,'frames':len(indices),'width':1024,'height':512}
  records.append(r);(F/'media_progress.json').write_text(json.dumps({'complete_items':len(records),'expected_items':len(ids)}));print('MEDIA',len(records),len(ids),flush=True)
(F/'media_manifest.json').write_text(json.dumps({'records':records,'av':av.__version__,'Pillow':PIL.__version__,'ffmpeg':av.library_versions,'labels_used':False,'gpu_started':False},indent=2)+'\n')
(F/'MEDIA_COMPLETE').write_text(sha(F/'media_manifest.json')+'\n')
