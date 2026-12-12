"""Command-line equivalent of the local upload workflow."""
import argparse
import json
from pathlib import Path
from pulseguard.pipeline import analyze_video
from pulseguard.visual import VisualDetector

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse a single-person face video locally.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--seconds", type=int, default=20, choices=[10,15,20,30])
    parser.add_argument("--output", type=Path, default=Path("outputs/analysis.json"))
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("Video file not found")
    result, _ = analyze_video(args.video, VisualDetector(), args.seconds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(result["decision"]["label"])
    print(result["decision"]["reason"])
    print("Saved:",args.output.resolve())
