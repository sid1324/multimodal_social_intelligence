"""Scientific plots from recorded attention; no generated or inferred heatmaps."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
P=Path(__file__).resolve().parent;D=P/'payload';O=P/'heatmaps'
rows=[json.loads(l) for l in (D/'inputs.jsonl').read_text().splitlines()]
index=[]
for ordinal,row in enumerate(rows):
 records={}
 for condition in ['clean','preserve_high','random','perturb_high']:
  f=P/'results/B1'/(hashlib.sha256((row['id']+'|'+condition).encode()).hexdigest()+'.json');records[condition]=json.loads(f.read_text())
 v=row['views']['correct'];ip=D/'media'/v['sheet_path'];assert hashlib.sha256(ip.read_bytes()).hexdigest()==v['sha256']
 rgb=np.array(Image.open(ip).convert('RGB'));assert rgb.shape==(512,1024,3)
 # Pinned patchifier groups2x2 raw16px patches, merging into32px visual tokens.
 # Row-major merged grid has16rows x32cols and512tokens, without image resize.
 scores=np.array(records['clean']['attention_scores']);assert scores.shape==(512,) and np.isfinite(scores).all()
 heat=scores.reshape(16,32);total=float(scores.sum());conditional=heat/total if total else heat
 fig,axs=plt.subplots(2,3,figsize=(16,6.6),layout='constrained')
 panels=[('Original eight-frame sheet',None),('Recorded attention (linear scale)',conditional),('Top25% attention: protected by low-token perturbation','top'),('Low25% tokens perturbed','preserve_high'),('Random25% tokens perturbed','random'),('High25% tokens perturbed: diagnostic control','perturb_high')]
 for ax,(title,value) in zip(axs.flat,panels):
  ax.imshow(rgb);ax.set_title(title,fontsize=10);ax.axis('off')
  if isinstance(value,np.ndarray):
   im=ax.imshow(value,extent=(-.5,1023.5,511.5,-.5),cmap='inferno',norm=Normalize(0,float(conditional.max())),alpha=.6,interpolation='nearest')
   cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.01);cb.ax.tick_params(labelsize=7);cb.set_label('Fraction of visual attention per token',fontsize=7)
  elif isinstance(value,str):
   ids=records['perturb_high' if value=='top' else value]['selected_patch_indices'];mask=np.zeros(512);mask[ids]=1
   overlay=np.zeros((16,32,4));overlay[:,:,:3]=[0,.9,1] if value=='top' else [1,.2,.15];overlay[:,:,3]=mask.reshape(16,32)*.65
   ax.imshow(overlay,extent=(-.5,1023.5,511.5,-.5),interpolation='nearest')
 fig.suptitle(f'VideoNorms development case {ordinal+1:02d} | B1 baseline | layer19, mean16heads, final prompt token',fontsize=12)
 fig.supxlabel(f'Observed allocation, not causal relevance. Visual attention mass: {total:.4f}. Masks show selected token positions, not new attention maps.',fontsize=9)
 name=f'case_{ordinal+1:02d}.png';fig.savefig(O/name,dpi=140);plt.close(fig)
 index.append({'case':ordinal+1,'id':row['id'],'norm':row['specific_norm'],'image_sha256':v['sha256'],'attention_mass_on_visual_tokens':total,'plot':name})
(O/'index.json').write_text(json.dumps({'mapping':'16x32merged grid,32px per visual token,unresized1024x512; native pinned patchifier row-major merge order','selection':'all32 fixed development cases in original order, no outcome-based filtering','scope':'B1 clean attention only, not HT/HR checkpoint comparison; masks not post-intervention heatmaps','cases':index},ensure_ascii=False,indent=2)+'\n')
print('Rendered32 recorded-attention plots with original inputs and actual intervention supports.')
