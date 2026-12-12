"""Evaluate every selected video, preserving failures and abstentions."""
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pulseguard.pipeline import analyze_video
from pulseguard.visual import VisualDetector


def summarise(rows):
    valid=[r for r in rows if r['error'] is None]
    y=np.array([r['label']=='fake' for r in valid],dtype=int)
    s=np.array([r['visual_score'] for r in valid])
    pred=s>=0.5
    tp=int(np.sum((y==1)&pred)); tn=int(np.sum((y==0)&~pred))
    fp=int(np.sum((y==0)&pred)); fn=int(np.sum((y==1)&~pred))
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    tnr=tn/(tn+fp) if tn+fp else 0.0
    positive=s[y==1]; negative=s[y==0]
    auc=float(np.mean((positive[:,None]>negative).astype(float)+0.5*(positive[:,None]==negative))) if len(positive) and len(negative) else None
    decided=[r for r in valid if r['hybrid_prediction'] is not None]
    return {'selected_videos':len(rows),'processed_videos':len(valid),'processing_errors':len(rows)-len(valid),
            'identities':len({r['subject'] for r in rows}),'real_videos':int((y==0).sum()),'fake_videos':int((y==1).sum()),
            'forced_visual_threshold':0.5,'confusion_matrix':{'TN':tn,'FP':fp,'FN':fn,'TP':tp},
            'visual_accuracy':(tp+tn)/len(valid) if valid else None,'balanced_accuracy':(recall+tnr)/2 if len(positive) and len(negative) else None,
            'fake_precision':precision,'fake_recall':recall,'fake_f1':2*precision*recall/(precision+recall) if precision+recall else 0.0,'roc_auc':auc,
            'hybrid_decided_videos':len(decided),'hybrid_abstentions':len(valid)-len(decided),
            'hybrid_coverage':len(decided)/len(valid) if valid else 0,
            'hybrid_accuracy_among_decided':sum(r['hybrid_prediction']==r['label'] for r in decided)/len(decided) if decided else None,
            'pulse_usable_videos':sum(r['pulse_usable'] for r in valid),
            'median_processing_seconds':float(np.median([r['elapsed_seconds'] for r in valid])) if valid else None,
            'interpretation':'Exploratory evaluation of a small, correlated subset. Not a general accuracy claim. No training or threshold tuning on these samples.'}


def main():
    samples=json.loads((ROOT/'evaluation'/'samples.json').read_text())
    out=ROOT/'evaluation'/'results'
    out.mkdir(exist_ok=True)
    detector=VisualDetector()
    rows=[]
    for i,sample in enumerate(samples):
        row=dict(sample,error=None)
        try:
            result,_=analyze_video(ROOT/sample['path'],detector,20)
            (out/(sample['id']+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
            row.update(visual_score=result['visual']['mean_fake_score'],visual_prediction='fake' if result['visual']['mean_fake_score']>=0.5 else 'real',
                       hybrid_label=result['decision']['label'],hybrid_prediction={'Potential manipulation':'fake','Low visual suspicion':'real'}.get(result['decision']['label']),
                       pulse_usable=result['pulse']['usable'],pulse_status=result['pulse']['status'],
                       pulse_reason='; '.join(result['pulse']['reasons']),duration_seconds=result['video']['duration_seconds'],
                       elapsed_seconds=result['elapsed_seconds'],coverage=result['quality']['coverage'],visual_frames=result['visual']['frames'])
            print(f"{i+1}/{len(samples)} {sample['id']} truth={sample['label']} score={row['visual_score']:.4f} assessment={row['hybrid_label']}",flush=True)
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'
            print('ERROR',sample['id'],row['error'],flush=True)
        rows.append(row)
        (out/'all_results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    metrics=summarise(rows)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':
    main()
