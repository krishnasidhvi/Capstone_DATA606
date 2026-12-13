import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

SECRET_KEY = os.environ.get('SECRET_KEY', 'change-me-in-production')

# Reject uploads larger than this (videos on the traffic desk need more room).
MAX_CONTENT_LENGTH = int(os.environ.get('MAX_UPLOAD_MB', '64')) * 1024 * 1024

# Weights of the YOLO licence-plate detector (class 0 = licence plate,
# class 1 = vehicle).
PLATE_MODEL_PATH = os.environ.get(
    'PLATE_MODEL_PATH',
    os.path.join(BASE_DIR, 'static', 'models', 'plate_detector.pt'),
)

# OCR engine: 'fast-plate-ocr' (default; a model trained on licence plates),
# 'easyocr' or 'tesseract' (general-purpose OCR, much less accurate here).
OCR_ENGINE = os.environ.get('OCR_ENGINE', 'fast-plate-ocr').lower()

# fast-plate-ocr model name (see its model zoo).
PLATE_OCR_MODEL = os.environ.get('PLATE_OCR_MODEL', 'cct-s-v2-global-model')

# Extra fast-plate-ocr models that double-check each reading (comma-separated;
# empty to disable). A reading they disagree with is flagged as uncertain.
PLATE_OCR_CHECK_MODELS = [m.strip() for m in os.environ.get(
    'PLATE_OCR_CHECK_MODELS', 'cct-xs-v2-global-model,cct-s-v1-global-model').split(',') if m.strip()]

# A copy of the main model fine-tuned on Indian and blurry plates
# (train_plate_reader.py). Its reading is used when it fits an Indian plate
# format; other plates go to PLATE_OCR_MODEL. Empty to disable.
PLATE_OCR_INDIA_MODEL = os.environ.get('PLATE_OCR_INDIA_MODEL', 'static/models/plate_reader_india.onnx')

# Plate-format rule applied to fast-plate-ocr readings (see plate_formats.py):
# 'auto' (default) fixes letter/digit mix-ups on plates that look Indian and
# leaves other countries' plates alone; 'india' always applies it; 'any' never.
PLATE_FORMAT = os.environ.get('PLATE_FORMAT', 'auto').lower()

# Margin added around a detected plate before OCR, as a fraction of its size.
# fast-plate-ocr reads slightly better with 5%; the others with a tight crop.
OCR_PAD = float(os.environ.get('OCR_PAD', '0.05' if OCR_ENGINE == 'fast-plate-ocr' else '0'))

# Only used when OCR_ENGINE is 'tesseract'. Leave empty to use the one on PATH.
TESSERACT_CMD = os.environ.get('TESSERACT_CMD', '')

# Images larger than 1.5 x TILE_SIZE pixels are also scanned in overlapping
# tiles of this size, which finds small, distant plates in large frames such
# as traffic-camera footage (slower: one detector run per tile). 0 disables.
TILE_SIZE = int(os.environ.get('TILE_SIZE', '640'))

# COCO-pretrained YOLO model that reports the type of vehicle each plate is
# on (car, motorcycle, bus, truck, bicycle). Downloaded on first use; empty
# disables it. Auto-rickshaws are not a COCO class and show up as car or
# motorcycle.
VEHICLE_TYPE_MODEL = os.environ.get('VEHICLE_TYPE_MODEL', 'static/models/yolo26n.pt')

# Minimum detector confidence for a plate (see evaluate.py for its effect).
DETECTION_CONFIDENCE = float(os.environ.get('DETECTION_CONFIDENCE', '0.35'))

# Set to 1 to keep a plate only if it lies on a detected vehicle (drops signs
# and posters; images with no detected vehicle keep every plate). Off by
# default: with the current detector it removes almost no false detections
# and loses a few plates in close-ups (see README).
REQUIRE_VEHICLE = os.environ.get('REQUIRE_VEHICLE', '0') == '1'

# Readings with a lower OCR confidence (0-1) are flagged as uncertain, as are
# readings the check models disagree with. fast-plate-ocr: confidence of its
# least certain character. EasyOCR: mean segment confidence.
OCR_MIN_CONFIDENCE = float(os.environ.get(
    'OCR_MIN_CONFIDENCE', '0.7' if OCR_ENGINE == 'fast-plate-ocr' else '0.5'))

# --- traffic desk (logged-in pages), privacy and limits ---------------------

# SQLite file for the reading log, watch-list, users and audit trail.
DATABASE_PATH = os.environ.get('DATABASE_PATH', os.path.join(BASE_DIR, 'instance', 'plates.db'))

# Delete logged readings (and their alerts) after this many days; 0 keeps them.
RETENTION_DAYS = int(os.environ.get('RETENTION_DAYS', '30'))

# Keep a small close-up of each logged plate, for review (1) or not (0).
STORE_CROPS = os.environ.get('STORE_CROPS', '1') == '1'

# Requests per minute per client address for the public upload page and API.
RATE_LIMIT_PER_MINUTE = int(os.environ.get('RATE_LIMIT_PER_MINUTE', '30'))

# Session cookie: not readable by scripts, not sent cross-site, and (set
# SESSION_COOKIE_SECURE=1 behind HTTPS) only sent over HTTPS.
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = 'Lax'
SESSION_COOKIE_SECURE = os.environ.get('SESSION_COOKIE_SECURE', '0') == '1'
PERMANENT_SESSION_LIFETIME = 8 * 3600   # log out after a shift

# Up to this many video frames are read per uploaded clip on the desk.
VIDEO_MAX_FRAMES = int(os.environ.get('VIDEO_MAX_FRAMES', '900'))

# Set to 1 only when the app runs behind a reverse proxy (Docker setup): trust
# its X-Forwarded-For/-Proto headers for the client address and https.
TRUST_PROXY = os.environ.get('TRUST_PROXY', '0') == '1'
