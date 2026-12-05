"""Plot verified base-model controls; never substitute them for trained results."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'audit/matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

source = ROOT/'runs/delta_videonorms_base_v1/score.json'
receipt = json.loads((ROOT/'audit/videonorms_base_reproduction.json').read_text())
assert receipt['status'] == 'exact_reproduction'
assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt['score_sha256']
result = json.loads(source.read_text())
conditions = ['visual_text','text_only','norm_only','frames_norm']
labels = ['Frames + transcript\n+ norm','Transcript\n+ norm','Norm only','Frames\n+ norm']
rows = [result['conditions'][c] for c in conditions]
y = np.arange(4)
fig, axes = plt.subplots(1,2,figsize=(9.2,3.8),sharey=True)
colors = ['#176B87','#5B7985','#9B650B','#73599D']
for i,row in enumerate(rows):
    point = row['binary_nll']; lo,hi = row['nll_source_bootstrap_ci95']
    axes[0].errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',color=colors[i],capsize=4)
    axes[1].scatter(100*row['balanced_accuracy'],i,color=colors[i],s=45)
    axes[1].annotate(f"{100*row['balanced_accuracy']:.1f}%",(100*row['balanced_accuracy'],i),
                     xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
axes[0].set_xlim(0,1.4);axes[0].set_xlabel('Conditional binary NLL (lower is better)')
axes[1].set_xlim(45,95);axes[1].set_xlabel('Balanced accuracy (%)')
axes[1].axvline(50,color='#999999',ls=':',lw=1)
for ax in axes:
    ax.grid(axis='x',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('VideoNorms base model: fixed modality controls',fontsize=13)
fig.text(.5,.015,'98 test rows, 7 source groups. NLL intervals are descriptive 95% source-bootstrap intervals.\n'
         'Balanced accuracy shows point estimates. These are unadapted-model results.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.12,1,.94))
out = ROOT/'figures';out.mkdir(exist_ok=True)
for ext in ('png','pdf'):
    fig.savefig(out/f'videonorms_base_controls.{ext}',dpi=180,bbox_inches='tight')
print(out/'videonorms_base_controls.png')
