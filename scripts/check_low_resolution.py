"""Check quality handling on one original/fake pair per subject at 160x120."""
import json
import sys
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pulseguard.pipeline import analyze_video
from pulseguard.visual import VisualDetector

samples=json.loads((ROOT/'evaluation'/'samples.json').read_text())
chosen=[s for s in samples if s['utterance']=='sa1']
out=ROOT/'evaluation'/'data'/'low_resolution'
out.mkdir(exist_ok=True)
detector=VisualDetector()
rows=[]
for sample in chosen:
    cap=cv2.VideoCapture(str(ROOT/sample['path']))
    fps=cap.get(cv2.CAP_PROP_FPS)
    path=out/(sample['id']+'.mp4')
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(160,120))
    if not writer.isOpened(): raise RuntimeError('MPEG4 encoder unavailable')
    while True:
        ok,frame=cap.read()
        if not ok: break
        writer.write(cv2.resize(frame,(160,120),interpolation=cv2.INTER_AREA))
    cap.release();writer.release()
    row={'id':sample['id'],'label':sample['label'],'transform':'Resize to 160x120 with INTER_AREA and encode MPEG4 at source fps'}
    try:
        result,_=analyze_video(path,detector,20)
        row.update(assessment=result['decision']['label'],reason=result['decision']['reason'],
                   face_width=result['quality']['face_width_px'],visual_score=result['visual']['mean_fake_score'],
                   pulse_status=result['pulse']['status'],elapsed_seconds=result['elapsed_seconds'],error=None)
    except ValueError as exc:
        row.update(assessment='Rejected input',error=str(exc))
    rows.append(row)
    print(sample['id'],row['assessment'],flush=True)
    (ROOT/'evaluation'/'results'/'low_resolution_checks.json').write_text(json.dumps(rows,indent=2))
