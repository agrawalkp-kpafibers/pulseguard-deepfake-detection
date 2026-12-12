import os
import threading
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import numpy as np
import torch
from transformers import ViTForImageClassification, ViTImageProcessor
from .config import VISUAL_MODEL_DIR, MODEL_ID, MODEL_REVISION


class VisualDetector:
    def __init__(self):
        torch.set_num_threads(min(4, os.cpu_count() or 2))
        self.processor = ViTImageProcessor.from_pretrained(str(VISUAL_MODEL_DIR), local_files_only=True)
        self.model = ViTForImageClassification.from_pretrained(str(VISUAL_MODEL_DIR), local_files_only=True, use_safetensors=True).eval()
        self.lock = threading.Lock()
        labels = self.model.config.id2label
        self.fake_idx = next(int(i) for i, name in labels.items() if name.lower() == "fake")

    def predict(self, crops, times, progress=None):
        scores = []
        with self.lock, torch.inference_mode():
            for i in range(0, len(crops), 2):
                inputs = self.processor(images=crops[i:i+2], return_tensors="pt")
                scores.extend(torch.softmax(self.model(**inputs).logits, dim=-1)[:, self.fake_idx].tolist())
                if progress:
                    progress(0.75 + 0.20 * min(i + 2, len(crops)) / len(crops), "Assessing sampled face images")
        arr = np.array(scores)
        return {"model": MODEL_ID, "revision": MODEL_REVISION, "frames": len(scores),
                "mean_fake_score": float(arr.mean()), "std_fake_score": float(arr.std()),
                "fake_vote_fraction": float(np.mean(arr >= 0.75)), "real_vote_fraction": float(np.mean(arr <= 0.25)),
                "frame_scores": [{"time_seconds": round(float(t), 3), "fake_score": round(float(s), 5)} for t, s in zip(times, scores)]}
