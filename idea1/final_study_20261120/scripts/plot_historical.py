"""Report figure from audited single-seed results; no fitted or simulated data."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'audit/matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data=json.loads((ROOT/'audit/historical_sensitivity.json').read_text())['comparisons']['B1']
out=ROOT/'figures'
out.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,2,figsize=(10,4.4))
panels=[('nll_difference',['all','wrong_okay','impossible'],
         ['All examples (291)','Wrong/Okay (187)','Impossible (87)'],1,
         'Conditional vote NLL difference','← Targeted better'),
        ('accuracy_difference',['untied','wrong_okay','impossible'],
         ['Untied examples (274)','Wrong/Okay (187)','Impossible (87)'],100,
         'Accuracy difference (percentage points)','Targeted better →')]
for ax,(metric,keys,labels,scale,title,direction) in zip(axes,panels):
    for y,key in enumerate(keys):
        d=data[key][metric]
        x,lo,hi=[scale*d[k] for k in ('point','ci_low','ci_high')]
        ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',color='#305e8b',capsize=4,linewidth=1.6)
    ax.axvline(0,color='#777777',linewidth=.9,linestyle='--')
    ax.set_yticks(range(3),labels)
    ax.invert_yaxis()
    ax.set_ylim(2.6,-.6)
    ax.set_title(title,fontsize=11,pad=14)
    ax.set_xlabel(direction,fontsize=9)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.16)
axes[0].set_xticks([-.10,-.05,0])
fig.suptitle('Historical seed 17: targeted regularizer minus clean SFT',fontsize=13,y=.98)
fig.text(.5,.035,'Points and image-group bootstrap 95% intervals. Stratified checks are post-hoc and unadjusted.\n'
         'A favorable NLL result does not establish improved accuracy or robustness across training seeds.',
         ha='center',fontsize=9,color='#444444')
fig.subplots_adjust(left=.19,right=.98,bottom=.25,top=.79,wspace=1.05)
for ext in ('png','pdf'):
    fig.savefig(out/f'historical_effects.{ext}',dpi=180,bbox_inches='tight')
print(out/'historical_effects.png')
