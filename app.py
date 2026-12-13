import base64
import os
import re
from functools import lru_cache

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config.from_object('config')

PLATE_CLASS_ID = 0
VEHICLE_CLASS_ID = 1
PLATE_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

# Older copies of this project shipped the weights under a misspelled name.
_LEGACY_MODEL_PATH = os.path.join(app.root_path, 'static', 'models', 'plate_detecor.pt')
# Older copies shipped a Windows build of Tesseract inside static/.
_BUNDLED_TESSERACT = os.path.join(app.root_path, 'static', 'models', 'Tesseract-OCR', 'tesseract.exe')


def model_path():
    path = app.config['PLATE_MODEL_PATH']
    if not os.path.exists(path) and os.path.exists(_LEGACY_MODEL_PATH):
        return _LEGACY_MODEL_PATH
    return path


@lru_cache(maxsize=1)
def get_model():
    """Load the YOLO plate detector once and reuse it across requests."""
    from ultralytics import YOLO

    path = model_path()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Plate detector weights not found at '{path}'. "
            "Run train_plate_detector.py, or set PLATE_MODEL_PATH."
        )
    return YOLO(path)


@lru_cache(maxsize=4)
def get_plate_reader(name):
    """Load a plate-specific OCR model once (downloaded on first use)."""
    from fast_plate_ocr import LicensePlateRecognizer

    return LicensePlateRecognizer(name, device='cpu')


@lru_cache(maxsize=1)
def get_reader():
    """Load the EasyOCR reader once (downloads its models on first use)."""
    import easyocr

    return easyocr.Reader(['en'], gpu=False, verbose=False)


# --- detection ---------------------------------------------------------------

def _on_vehicle(plate_box, vehicle_boxes, margin=0.1, skip_top=0.25):
    """True if the plate's centre lies on a vehicle: inside its box enlarged
    by `margin`, and below its top `skip_top` fraction (windscreen and roof,
    where signs behind the car show through but plates never are)."""
    cx = (plate_box[0] + plate_box[2]) / 2
    cy = (plate_box[1] + plate_box[3]) / 2
    for x1, y1, x2, y2 in vehicle_boxes:
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        top = y1 + (y2 - y1) * skip_top
        if x1 - mx <= cx <= x2 + mx and top - my <= cy <= y2 + my:
            return True
    return False


def detect_plates(image, require_vehicle=None, min_confidence=None):
    """Find licence plates in a BGR image.

    Returns a list of dicts with 'box' (x1, y1, x2, y2), 'confidence' and
    'crop'. With require_vehicle (default: the REQUIRE_VEHICLE setting), a
    plate is kept only if it sits on a detected vehicle, which removes signs
    and posters. Images in which no vehicle is found at all, such as plate
    close-ups, keep every plate. Plates below min_confidence (default: the
    DETECTION_CONFIDENCE setting) are dropped.
    """
    if require_vehicle is None:
        require_vehicle = app.config['REQUIRE_VEHICLE']
    if min_confidence is None:
        min_confidence = app.config['DETECTION_CONFIDENCE']
    height, width = image.shape[:2]
    plates, vehicles = [], []
    # Vehicles use the model's default threshold; plates use min_confidence.
    for result in get_model()(image, conf=min(0.25, min_confidence), verbose=False):
        classes = result.boxes.cls.cpu().numpy()
        rects = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        for cls, rect, conf in zip(classes, rects, confs):
            x1, y1, x2, y2 = (int(v) for v in rect)
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, width), min(y2, height)
            if x2 <= x1 or y2 <= y1:
                continue
            if int(cls) == VEHICLE_CLASS_ID:
                vehicles.append((x1, y1, x2, y2))
            elif int(cls) == PLATE_CLASS_ID and conf >= min_confidence:
                plates.append({
                    'box': (x1, y1, x2, y2),
                    'confidence': float(conf),
                    'crop': image[y1:y2, x1:x2].copy(),
                })
    if require_vehicle and vehicles:
        plates = [p for p in plates if _on_vehicle(p['box'], vehicles)]
    return plates


# --- OCR ---------------------------------------------------------------------

def _clean(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def plate_crop(image, box):
    """Crop a plate for OCR, with the margin the configured engine works best with."""
    x1, y1, x2, y2 = box
    pad = app.config['OCR_PAD']
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return image[max(0, y1 - py):y2 + py, max(0, x1 - px):x2 + px]


def _reading(text='', confidence=0.0, region=None, alternatives=()):
    return {'text': text, 'confidence': float(confidence), 'region': region,
            'alternatives': list(alternatives)}


def read_plate_fast(plate):
    """Read a plate with fast-plate-ocr: small transformers trained on plates
    from 65+ countries.

    The main model gives the reading. The check models read the plate too;
    readings that differ are returned as alternatives, which marks the result
    as uncertain. On the benchmarks every wrong reading had a disagreement.
    """
    rgb = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
    pred = get_plate_reader(app.config['PLATE_OCR_MODEL']).run(rgb, return_confidence=True)[0]
    text = _clean(pred.plate)
    if not text:
        return _reading()
    # The weakest character decides how far the whole reading can be trusted.
    conf = np.asarray(pred.char_probs).ravel()[:len(pred.plate)].min()
    region = pred.region if pred.region and (pred.region_prob or 0) >= 0.8 else None
    others = [_clean(get_plate_reader(name).run(rgb)[0].plate) for name in app.config['PLATE_OCR_CHECK_MODELS']]
    alternatives = dict.fromkeys(t for t in others if t and t != text)
    return _reading(text, conf, region, alternatives)


def read_plate_easyocr(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    # Plate crops are often tiny; scale to a fixed height before OCR.
    scale = 100 / gray.shape[0]
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    found = get_reader().readtext(gray, allowlist=PLATE_CHARS)
    if not found:
        return _reading()

    def top(box):
        return min(p[1] for p in box)

    def height(box):
        return max(p[1] for p in box) - top(box)

    # Keep only text about as tall as the main characters, dropping small
    # print such as state names and dealer frames.
    tallest = max(height(box) for box, _, _ in found)
    kept = [r for r in found if height(r[0]) >= 0.6 * tallest]
    # Read rows top to bottom, then left to right.
    kept.sort(key=lambda r: (round(top(r[0]) / (0.6 * tallest)), r[0][0][0]))
    text = _clean(''.join(t for _, t, _ in kept))
    # Confidence of the reading: per-segment scores weighted by length.
    chars = sum(len(_clean(t)) for _, t, _ in kept)
    conf = sum(c * len(_clean(t)) for _, t, c in kept) / chars if chars else 0.0
    return _reading(text, conf)


def read_plate_tesseract(plate):
    import pytesseract

    if app.config['TESSERACT_CMD']:
        pytesseract.pytesseract.tesseract_cmd = app.config['TESSERACT_CMD']
    elif os.path.exists(_BUNDLED_TESSERACT):
        pytesseract.pytesseract.tesseract_cmd = _BUNDLED_TESSERACT
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((2, 1), np.uint8)
    img = cv2.erode(gray, kernel, iterations=1)
    img = cv2.dilate(img, kernel, iterations=1)
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words = [(w, float(c)) for w, c in zip(data['text'], data['conf']) if _clean(w) and float(c) >= 0]
    text = _clean(''.join(w for w, _ in words))
    conf = sum(c for _, c in words) / len(words) / 100 if words else 0.0
    return _reading(text, conf)


def read_plate(plate):
    """OCR a cropped plate. Returns a dict: 'text' (A-Z/0-9 only), 'confidence'
    (0-1), 'region' (country, or None) and 'alternatives' (other readings)."""
    engine = app.config['OCR_ENGINE']
    if engine == 'tesseract':
        return read_plate_tesseract(plate)
    if engine == 'easyocr':
        return read_plate_easyocr(plate)
    return read_plate_fast(plate)


# --- pipeline and output -----------------------------------------------------

def is_uncertain(reading):
    """A reading needs checking if it is very short, low-confidence, or the
    OCR models disagree about it."""
    return (len(reading['text']) < 2
            or reading['confidence'] < app.config['OCR_MIN_CONFIDENCE']
            or bool(reading['alternatives']))


def analyse(image):
    """Detect and read every plate. Returns JSON-friendly dicts plus crops."""
    plates = []
    for plate in detect_plates(image):
        reading = read_plate(plate_crop(image, plate['box']))
        plates.append({
            'text': reading['text'],
            'alternatives': reading['alternatives'],
            'region': reading['region'],
            'detection_confidence': round(plate['confidence'], 3),
            'ocr_confidence': round(reading['confidence'], 3),
            'uncertain': is_uncertain(reading),
            'box': list(plate['box']),
            'crop': plate['crop'],
        })
    return plates


def _data_uri(image, max_side=None):
    if max_side and max(image.shape[:2]) > max_side:
        s = max_side / max(image.shape[:2])
        image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode() if ok else None


def annotate(image, plates):
    """Draw plate boxes and readings, and return the image as a data URI."""
    out = image.copy()
    thickness = max(2, round(max(out.shape[:2]) / 400))
    for plate in plates:
        x1, y1, x2, y2 = plate['box']
        colour = (0, 165, 255) if plate['uncertain'] else (0, 200, 0)  # orange / green (BGR)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)
        label = plate['text'] + ('?' if plate['uncertain'] and plate['text'] else '')
        if label:
            scale = thickness / 3
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            ty = y1 - 6 if y1 - th - 12 > 0 else y2 + th + 6
            tx = max(0, min(x1, out.shape[1] - tw - 6))  # keep the label inside the image
            cv2.rectangle(out, (tx, ty - th - 6), (tx + tw + 6, ty + 6), colour, -1)
            cv2.putText(out, label, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness)
    return _data_uri(out, max_side=1280)


def _read_upload():
    """Return (image, None) or (None, error message)."""
    file = request.files.get('input_img')
    if file is None or file.filename == '':
        return None, 'Please choose an image to upload.'
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None, 'That file is not a readable image.'
    return image, None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    image, error = _read_upload()
    if error:
        return render_template('index.html', error=error), 400
    try:
        plates = analyse(image)
    except FileNotFoundError as exc:
        app.logger.error(exc)
        return render_template('index.html', error=str(exc)), 500

    for plate in plates:
        app.logger.info('Plate %r (detection %.2f, OCR %.2f)', plate['text'],
                        plate['detection_confidence'], plate['ocr_confidence'])
        plate['crop_uri'] = _data_uri(plate['crop'])
    return render_template('index.html', plates=plates, result_image=annotate(image, plates))


@app.route('/api/detect', methods=['POST'])
def api_detect():
    """JSON API: POST an image as multipart field 'input_img'."""
    image, error = _read_upload()
    if error:
        return jsonify(error=error), 400
    try:
        plates = analyse(image)
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 500
    for plate in plates:
        del plate['crop']
    return jsonify(plates=plates)


if __name__ == '__main__':
    # macOS AirPlay Receiver holds port 5000; use e.g. PORT=5001 there.
    app.run(port=int(os.environ.get('PORT', 5000)), debug=os.environ.get('FLASK_DEBUG') == '1')
