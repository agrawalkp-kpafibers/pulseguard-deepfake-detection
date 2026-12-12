"""Functional checks only. A repeated portrait is NOT a labelled deepfake benchmark."""
import json
import sys
import urllib.request
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pulseguard.pipeline import analyze_video
from pulseguard.visual import VisualDetector

tmp = ROOT / "tmp"
tmp.mkdir(exist_ok=True)
portrait = tmp / "mediapipe_portrait.jpg"
if not portrait.exists():
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-assets/portrait.jpg", portrait)
frame = cv2.imread(str(portrait))
h,w = frame.shape[:2]
frame = cv2.resize(frame,(int(w*480/h)//2*2,480))
path = tmp / "static_portrait_fixture.avi"
writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (frame.shape[1],frame.shape[0]))
assert writer.isOpened()
for _ in range(300):
    writer.write(frame)
writer.release()
detector = VisualDetector()
result, previews = analyze_video(path, detector, 10)
assert result['visual']['frames'] >= 4
assert result['pulse']['usable'] is False, 'Still image must not supply valid pulse evidence'
assert 0 <= result['visual']['mean_fake_score'] <= 1
json.dumps(result, allow_nan=False)
(tmp/'smoke_result.json').write_text(json.dumps(result,indent=2))
for i, preview in enumerate(previews):
    cv2.imwrite(str(tmp/f'preview_{i}.jpg'), cv2.cvtColor(preview['image'],cv2.COLOR_RGB2BGR))
blank = tmp/'blank_fixture.avi'
writer=cv2.VideoWriter(str(blank),cv2.VideoWriter_fourcc(*'MJPG'),30,(320,240))
for _ in range(60):
    writer.write(np.full((240,320,3),128,np.uint8))
writer.release()
try:
    analyze_video(blank,detector,10)
    raise AssertionError('Blank video was accepted')
except ValueError as exc:
    assert 'No usable single face' in str(exc)
print(json.dumps({'functional_smoke':'passed','analysed_seconds':result['video']['analysed_seconds'],
                  'processing_seconds':result['elapsed_seconds'],'visual_frames':result['visual']['frames'],
                  'pulse_status':result['pulse']['status'], 'blank_video':'correctly rejected',
                  'fixture':'Repeated MediaPipe portrait; not a real/fake evaluation dataset'},indent=2))
