"""Plot only the frozen completed primary analysis; per-seed points have no CIs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'audit/h1_full400_analysis.json').read_text())
assert d['bootstrap']['n_examples']==400 and d['bootstrap']['reps']==2000
fig,ax=plt.subplots(figsize=(7.2,3.5))
labels=['Seed 17','Seed 29','Seed 43','Three-seed mean']
values=[100*d['seed_differences'][str(s)] for s in (17,29,43)]+[100*d['bootstrap']['point']]
for y,value in enumerate(values[:3]):
 ax.scatter(value,y,color='#586779',s=46,zorder=3)
 ax.annotate(f'{value:+.2f}',(value,y),xytext=(8,5),textcoords='offset points',fontsize=10)
m=values[3];lo=100*d['bootstrap']['ci_low'];hi=100*d['bootstrap']['ci_high']
ax.errorbar(m,3,xerr=[[m-lo],[hi-m]],fmt='D',color='#9b332f',capsize=5,markersize=7,lw=2)
ax.annotate(f'{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]',(m,3),xytext=(0,12),textcoords='offset points',ha='center',fontsize=10,color='#9b332f')
ax.axvline(0,color='#555555',lw=1,ls='--');ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlim(-9,1);ax.set_ylim(3.6,-.6)
ax.set_xlabel('Curriculum minus mixture joint accuracy (percentage points)')
ax.set_title('Fixed EgoNormia primary evaluation: every seed favors mixture',fontsize=11,pad=13)
ax.grid(axis='x',alpha=.15);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
fig.text(.5,.02,'400 items; 348 source groups; 2,000 paired bootstrap replicates.\nMean interval is conditional on fixed seed/runtime pairs and author-code grouping; exact metadata join unresolved.',ha='center',fontsize=7)
fig.tight_layout(rect=[0,.12,1,1]);fig.savefig(root/'figures/h1_primary_effect.png',dpi=220);fig.savefig(root/'figures/h1_primary_effect.pdf');plt.close(fig)
