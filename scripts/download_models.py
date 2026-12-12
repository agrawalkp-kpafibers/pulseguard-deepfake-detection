"""Fetch pinned public model assets. No inference code is downloaded or executed."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pulseguard.config import MODEL_ID, MODEL_REVISION, VISUAL_MODEL_DIR, FACE_MODEL


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print("Present:", dest.name, flush=True)
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print("Downloading:", dest.name, flush=True)
    with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as out:
        while block := response.read(1024 * 1024):
            out.write(block)
    part.replace(dest)
    print("Saved:", dest.name, dest.stat().st_size, "bytes", flush=True)


def main():
    base = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/"
    for name in ["config.json", "preprocessor_config.json", "model.safetensors", "README.md"]:
        fetch(base + name, VISUAL_MODEL_DIR / name)
    fetch("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", FACE_MODEL)
    manifest = {"visual_model": MODEL_ID, "revision": MODEL_REVISION,
                "visual_license": "Apache-2.0 (publisher model card)", "files": {}}
    for path in [*VISUAL_MODEL_DIR.iterdir(), FACE_MODEL]:
        if path.is_file():
            manifest["files"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT / "models" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Models ready.", flush=True)


if __name__ == "__main__":
    main()
