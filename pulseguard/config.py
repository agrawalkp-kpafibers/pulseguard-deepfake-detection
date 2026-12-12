from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "dima806/deepfake_vs_real_image_detection"
MODEL_REVISION = "29e4cf9efc543845610045f6ba7e88e5cf9d9301"
VISUAL_MODEL_DIR = ROOT / "models" / "visual"
FACE_MODEL = ROOT / "models" / "face_landmarker.task"
COLLEGE = "SHRI RAMDEOBABA COLLEGE OF ENGINEERING AND MANAGEMENT, NAGPUR"
REGIONS = {
    "Forehead": [109, 10, 338, 337, 151, 108],
    "Left cheek": [50, 101, 205, 187, 123],
    "Right cheek": [280, 330, 425, 411, 352],
}
