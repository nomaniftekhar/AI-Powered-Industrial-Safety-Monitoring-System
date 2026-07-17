"""Global settings for industrial safety monitoring."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
ZONE_FILE = ROOT / "data" / "zones.json"

# Detection — standard YOLOv8 (person class from COCO)
MODEL_NAME = "yolov8n.pt"
CONFIDENCE = 0.40
IOU = 0.45
DEVICE = "cpu"  # set to "0" for CUDA GPU

# PPE color heuristics (HSV) inside each person box
# Hi-vis vest: neon yellow / lime / orange
VEST_HSV_RANGES = [
    ((15, 80, 80), (40, 255, 255)),   # yellow-green
    ((5, 100, 100), (20, 255, 255)),  # orange
]
VEST_MIN_RATIO = 0.08  # fraction of torso ROI that must match

# Hard hat: yellow / white / red / orange in head ROI
HELMET_HSV_RANGES = [
    ((15, 60, 80), (40, 255, 255)),    # yellow
    ((0, 0, 170), (180, 50, 255)),     # white / light
    ((0, 100, 80), (10, 255, 255)),    # red
    ((160, 100, 80), (180, 255, 255)), # red wrap
    ((5, 100, 100), (20, 255, 255)),   # orange
]
HELMET_MIN_RATIO = 0.12

# Alerts
ALERT_COOLDOWN_SEC = 3.0
REQUIRE_HELMET = True
REQUIRE_VEST = True
CHECK_RESTRICTED_ZONES = True

# Display
WINDOW_NAME = "Industrial Safety Monitor"
SHOW_FPS = True
