from pathlib import Path
import subprocess,hashlib,json,concurrent.futures
r=Path(__file__).resolve().parent
cli=str(Path('final_study_20261120/.colab-bin/colab').resolve())
data=r/'payload.tar.gz'; pieces=[]
with data.open('rb') as f:
 i=0
 while chunk:=f.read(16*1024*1024):
  p=r/f'payload.part{i:03}';p.write_bytes(chunk);pieces.append((p,hashlib.sha256(chunk).hexdigest()));i+=1
(r/'upload_manifest.json').write_text(json.dumps({'sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'bytes':data.stat().st_size,'parts':[{ 'name':p.name,'sha256':h} for p,h in pieces]},indent=2))
def upload(pair):
 p,h=pair
 q=subprocess.run([cli,'upload','-s','srer-matched-colab-v1',str(p),'/content/srer-matched-v1/'+p.name],capture_output=True,text=True,timeout=180)
 print(json.dumps({'part':p.name,'exit':q.returncode}),flush=True)
 return {'part':p.name,'exit':q.returncode}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(upload,pieces))
(r/'upload_results.json').write_text(json.dumps(results,indent=2))
assert all(x['exit']==0 for x in results)
print('CHUNKS_UPLOADED',flush=True)
