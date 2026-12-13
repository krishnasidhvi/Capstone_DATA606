import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

SECRET_KEY = os.environ.get('SECRET_KEY', 'change-me-in-production')

# Reject uploads larger than 16 MB.
MAX_CONTENT_LENGTH = 16 * 1024 * 1024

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
