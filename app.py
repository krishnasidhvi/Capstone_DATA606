import base64
import os
import re
from functools import lru_cache

import cv2
import numpy as np
import time
from collections import defaultdict, deque

from flask import Flask, g, jsonify, render_template, request, session
from flask_wtf.csrf import CSRFProtect

import desk
import i18n
import plate_formats
import storage

app = Flask(__name__)
app.config.from_object('config')
csrf = CSRFProtect(app)
if app.config['TRUST_PROXY']:
    # Behind a reverse proxy (deploy/Caddyfile): take the client address and
    # https scheme from its X-Forwarded-* headers, so rate limits and logs see
    # the real client. Only enable it when a proxy is actually in front.
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.register_blueprint(desk.bp)


@app.before_request
def _per_request():
    lang = request.args.get('lang')
    if lang in i18n.LANGUAGES:
        session['lang'] = lang
    g.lang = session.get('lang', 'en')
    desk.load_user()


@app.context_processor
def _template_globals():
    return {'_': lambda text: i18n.translate(text, g.get('lang', 'en')), 'lang': g.get('lang', 'en'),
            'current_user': g.get('user')}


app.jinja_env.globals['_'] = lambda text: i18n.translate(text, g.get('lang', 'en'))

# --- rate limiting (per client address, in memory) ------------------------------

_recent = defaultdict(deque)


def rate_limited():
    """True if this client sent more than RATE_LIMIT_PER_MINUTE requests in
    the last minute. Behind a reverse proxy, configure it to pass the real
    address (see README: Deploying)."""
    limit = app.config['RATE_LIMIT_PER_MINUTE']
    if not limit:
        return False
    now = time.monotonic()
    hits = _recent[request.remote_addr]
    while hits and now - hits[0] > 60:
        hits.popleft()
    hits.append(now)
    return len(hits) > limit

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


@lru_cache(maxsize=1)
def get_vehicle_model():
    """COCO-pretrained YOLO model for vehicle types (downloaded on first use)."""
    from ultralytics import YOLO

    return YOLO(app.config['VEHICLE_TYPE_MODEL'])


# COCO classes that are vehicles, and how they are reported.
VEHICLE_TYPES = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}


def vehicle_types(image, plate_boxes):
    """Type of the vehicle each plate is on ('car', 'motorcycle', ... or None).
    A plate belongs to the smallest vehicle box containing its centre."""
    if not plate_boxes or not app.config['VEHICLE_TYPE_MODEL']:
        return [None] * len(plate_boxes)
    vehicles = []
    for result in get_vehicle_model()(image, classes=list(VEHICLE_TYPES), conf=0.3, verbose=False):
        for cls, rect in zip(result.boxes.cls.cpu().numpy(), result.boxes.xyxy.cpu().numpy()):
            vehicles.append((VEHICLE_TYPES[int(cls)], rect))
    types = []
    for x1, y1, x2, y2 in plate_boxes:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        holding = [(float((r[2] - r[0]) * (r[3] - r[1])), name) for name, r in vehicles
                   if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]]
        types.append(min(holding)[1] if holding else None)
    return types


@lru_cache(maxsize=4)
def get_plate_reader(name):
    """Load a plate-specific OCR model once: a fast-plate-ocr model name
    (downloaded on first use), or the path of an .onnx model with its .yaml
    plate config beside it."""
    from fast_plate_ocr import LicensePlateRecognizer

    if name.endswith('.onnx'):
        path = name if os.path.isabs(name) else os.path.join(app.root_path, name)
        return LicensePlateRecognizer(onnx_model_path=path, plate_config_path=path[:-5] + '.yaml', device='cpu')
    return LicensePlateRecognizer(name, device='cpu')


def plate_probabilities(reader, rgb):
    """Per-slot character probabilities, shape (slots, alphabet), and the
    region probabilities (or None) for one RGB plate crop."""
    from fast_plate_ocr.core.process import resize_image

    cfg = reader.config
    x = resize_image(rgb, cfg.img_height, cfg.img_width, cfg.image_color_mode,
                     cfg.keep_aspect_ratio, cfg.interpolation)
    names = [reader.plate_output_name] + ([reader.region_output_name] if reader.has_region_head else [])
    out = reader.model.run(names, {'input': x[None]})
    region = out[1][0] if len(out) > 1 else None
    return out[0].reshape(cfg.max_plate_slots, -1), region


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


def _tile_origins(length, tile, overlap):
    """Start offsets of overlapping tiles covering [0, length)."""
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    starts = list(range(0, length - tile, step)) + [length - tile]
    return sorted(set(starts))


def _raw_detections(image, conf):
    """(class, (x1, y1, x2, y2), confidence) for every box in the image.

    Large images are also scanned in overlapping full-resolution tiles
    (TILE_SIZE pixels), so plates far from the camera are not shrunk away
    when the whole frame is resized for the model. Boxes cut by a tile edge
    are dropped (the overlap shows them whole in another tile) and
    duplicates are merged."""
    height, width = image.shape[:2]
    windows = [(0, 0, image, False)]
    tile = app.config['TILE_SIZE']
    if tile and max(height, width) > 1.5 * tile:
        for y in _tile_origins(height, tile, 0.25):
            for x in _tile_origins(width, tile, 0.25):
                windows.append((x, y, image[y:y + tile, x:x + tile], True))
    found = []
    for x0, y0, window, is_tile in windows:
        h, w = window.shape[:2]
        for result in get_model()(window, conf=conf, verbose=False):
            classes = result.boxes.cls.cpu().numpy()
            rects = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            for cls, rect, c in zip(classes, rects, confs):
                x1, y1, x2, y2 = (float(v) for v in rect)
                if is_tile:
                    # Inside a tile: skip boxes touching an edge that is not the image border.
                    cut = ((x1 < 2 and x0 > 0) or (y1 < 2 and y0 > 0)
                           or (x2 > w - 2 and x0 + w < width) or (y2 > h - 2 and y0 + h < height))
                    if cut:
                        continue
                found.append((int(cls), (x1 + x0, y1 + y0, x2 + x0, y2 + y0), float(c)))
    if len(windows) == 1:
        return found
    merged = []
    for cls in {f[0] for f in found}:
        group = [f for f in found if f[0] == cls]
        boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for _, b, _ in group]
        keep = cv2.dnn.NMSBoxes(boxes, [c for _, _, c in group], 0.0, 0.5)
        kept = []
        for f in sorted((group[i] for i in np.array(keep).ravel()), key=lambda f: -f[2]):
            # A tile can see part of a plate as a smaller box inside the whole one.
            if not any(_inside(f[1], k[1]) > 0.8 or _inside(k[1], f[1]) > 0.8 for k in kept):
                kept.append(f)
        merged += kept
    return merged


def _inside(a, b):
    """Share of box a that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area else 0.0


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
    for cls, rect, conf in _raw_detections(image, min(0.25, min_confidence)):
        x1, y1, x2, y2 = (int(v) for v in rect)
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, width), min(y2, height)
        if x2 <= x1 or y2 <= y1:
            continue
        if cls == VEHICLE_CLASS_ID:
            vehicles.append((x1, y1, x2, y2))
        elif cls == PLATE_CLASS_ID and conf >= min_confidence:
            plates.append({
                'box': (x1, y1, x2, y2),
                'confidence': conf,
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


def _read_with(name, rgb):
    """(text, per-character probabilities, region) from one fast-plate-ocr model,
    decoded with the PLATE_FORMAT rule (see plate_formats.py)."""
    reader = get_plate_reader(name)
    probs, region_probs = plate_probabilities(reader, rgb)
    cfg = reader.config
    text, char_probs, matched = plate_formats.decode(probs, cfg.alphabet, cfg.pad_char, app.config['PLATE_FORMAT'])
    region = matched
    if region is None and region_probs is not None and cfg.plate_regions and region_probs.max() >= 0.8:
        region = cfg.plate_regions[int(region_probs.argmax())]
    return _clean(text), char_probs, region


def read_plate_fast(plate):
    """Read a plate with fast-plate-ocr models: small transformers trained on
    plates from 65+ countries.

    If PLATE_OCR_INDIA_MODEL is set (a copy fine-tuned on Indian and blurry
    plates) and its reading fits an Indian format, that reading is used, and
    its own confidence decides whether it is uncertain. Otherwise the main
    global model reads the plate and the check models read it too; readings
    that differ are returned as alternatives, which marks the result as
    uncertain.
    """
    rgb = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
    models = [app.config['PLATE_OCR_MODEL']] + app.config['PLATE_OCR_CHECK_MODELS']
    india = app.config['PLATE_OCR_INDIA_MODEL']
    reading = None
    if india and app.config['PLATE_FORMAT'] != 'any':
        reading = _read_with(india, rgb)
        if reading[2] == 'India':
            # The global models misread most Indian plates, so their
            # disagreement says little here; confidence alone flags doubt.
            models = []
        else:
            reading = None
    if reading is None:
        reading = _read_with(models[0], rgb)
        models = models[1:]
    text, char_probs, region = reading
    if not text:
        return _reading()
    # The weakest character decides how far the whole reading can be trusted.
    conf = float(np.min(char_probs)) if len(char_probs) else 0.0
    others = [_read_with(name, rgb)[0] for name in models]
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
    found = detect_plates(image)
    types = vehicle_types(image, [p['box'] for p in found])
    for plate, vehicle in zip(found, types):
        reading = read_plate(plate_crop(image, plate['box']))
        plates.append({
            'vehicle': vehicle,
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
    return _data_uri(annotate_image(image, plates), max_side=1280)


def annotate_image(image, plates):
    """A copy of the image with plate boxes and readings drawn on it."""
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
    return out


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
    if rate_limited():
        return render_template('index.html', error=i18n.translate(
            'Too many requests. Please wait a minute and try again.', g.lang)), 429
    image, error = _read_upload()
    if error:
        return render_template('index.html', error=error), 400
    try:
        plates = analyse(image)
    except FileNotFoundError as exc:
        app.logger.error(exc)
        return render_template('index.html', error=str(exc)), 500

    # Plate numbers are personal data: the public page logs only counts.
    app.logger.info('Public upload: %d plates, %d uncertain', len(plates), sum(p['uncertain'] for p in plates))
    for plate in plates:
        plate['crop_uri'] = _data_uri(plate['crop'])
    return render_template('index.html', plates=plates, result_image=annotate(image, plates))


@app.route('/api/detect', methods=['POST'])
@csrf.exempt
def api_detect():
    """JSON API: POST an image as multipart field 'input_img'.

    With an officer's API key (header X-API-Key) and form field 'source'
    (camera name), the readings are also logged to the traffic desk and the
    response includes watch-list alerts."""
    key = request.headers.get('X-API-Key')
    user = storage.user_by_api_key(key) if key else None
    if key and (user is None or desk.ROLE_RANK[user['role']] < desk.ROLE_RANK['officer']):
        return jsonify(error='Invalid API key.'), 401
    if user is None and rate_limited():
        return jsonify(error='Too many requests. Please wait a minute and try again.'), 429
    image, error = _read_upload()
    if error:
        return jsonify(error=error), 400
    try:
        plates = analyse(image)
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 500
    if user:
        source = request.form.get('source', '').strip() or user['username']
        for plate in plates:
            plate['reading_id'], plate['alerts'] = storage.log_reading(plate, source)
        storage.audit(user['username'], 'api-log', f'{source}: {len(plates)} plates')
    for plate in plates:
        del plate['crop']
    return jsonify(plates=plates)


if __name__ == '__main__':
    # macOS AirPlay Receiver holds port 5000; use e.g. PORT=5001 there.
    app.run(port=int(os.environ.get('PORT', 5000)), debug=os.environ.get('FLASK_DEBUG') == '1')
