"""Create a report-ready plot from measured evaluation output only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evaluation'/'results'
rows=json.loads((OUT/'all_results.json').read_text())
metrics=json.loads((OUT/'metrics.json').read_text())
rows=[r for r in rows if r['error'] is None]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig,axes=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1,1.2]})
cm=metrics['confusion_matrix']
matrix=np.array([[cm['TN'],cm['FP']],[cm['FN'],cm['TP']]])
axes[0].imshow(matrix,cmap='Blues',vmin=0,vmax=max(matrix.max(),1))
for (i,j),value in np.ndenumerate(matrix):
    axes[0].text(j,i,str(value),ha='center',va='center',fontsize=22,color='white' if value>matrix.max()/2 else '#172b4d')
axes[0].set(xticks=[0,1],yticks=[0,1],xticklabels=['Real','Fake'],yticklabels=['Real','Fake'],xlabel='Predicted class at score 0.5',ylabel='Dataset label',title='Visual-only confusion matrix')
rng=np.random.default_rng(42)
for i,(label,color) in enumerate([('real','#087f8c'),('fake','#d66b4d')]):
    scores=[r['visual_score'] for r in rows if r['label']==label]
    axes[1].scatter(i+rng.uniform(-.12,.12,len(scores)),scores,c=color,s=42,alpha=.8,edgecolors='white',linewidth=.5)
axes[1].axhline(.5,color='#697386',linestyle='--',linewidth=1,label='Forced binary threshold')
axes[1].set(xticks=[0,1],xticklabels=['Original videos','Face-swapped videos'],ylabel='Visual manipulation score',ylim=(-.03,1.03),xlim=(-.5,1.5),title='One point per evaluated video')
axes[1].grid(axis='y',alpha=.2)
axes[1].legend(loc='lower right',fontsize=9)
fig.suptitle(f"PulseGuard exploratory evaluation · {metrics['processed_videos']} videos / {metrics['identities']} source subjects",fontsize=14)
fig.text(.5,.01,'Small correlated subset; scores are uncalibrated. These results do not establish general detection accuracy.',ha='center',fontsize=9,color='#52637b')
fig.tight_layout(rect=[0,.05,1,.93])
fig.savefig(OUT/'evaluation_summary.png',dpi=180)
print(OUT/'evaluation_summary.png')
