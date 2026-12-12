import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

SECRET_KEY = os.environ.get('SECRET_KEY', 'change-me-in-production')

# Reject uploads larger than 16 MB.
MAX_CONTENT_LENGTH = 16 * 1024 * 1024

# Weights of the YOLOv8 licence-plate detector (class 0 = licence plate).
PLATE_MODEL_PATH = os.environ.get(
    'PLATE_MODEL_PATH',
    os.path.join(BASE_DIR, 'static', 'models', 'plate_detector.pt'),
)

# Only used when OCR_ENGINE is 'tesseract'. Leave empty to use the one on PATH.
TESSERACT_CMD = os.environ.get('TESSERACT_CMD', '')

# 'easyocr' (default, more accurate on plates) or 'tesseract'.
OCR_ENGINE = os.environ.get('OCR_ENGINE', 'easyocr').lower()

# Minimum detector confidence for a plate. With the vehicle filter, on the
# test split 0.35 gives precision 0.93 / recall 0.87, against 0.87 / 0.89 at
# YOLO's default 0.25 (see evaluate.py).
DETECTION_CONFIDENCE = float(os.environ.get('DETECTION_CONFIDENCE', '0.35'))

# Keep a plate only if it lies on a detected vehicle (drops signs/posters).
# Images with no detected vehicle, such as plate close-ups, keep every plate.
REQUIRE_VEHICLE = os.environ.get('REQUIRE_VEHICLE', '1') != '0'

# Readings with a lower OCR confidence (0-1) are flagged as uncertain. On the
# benchmark, readings at or above 0.5 are exactly right 60% of the time,
# against 26% for all readings.
OCR_MIN_CONFIDENCE = float(os.environ.get('OCR_MIN_CONFIDENCE', '0.5'))
