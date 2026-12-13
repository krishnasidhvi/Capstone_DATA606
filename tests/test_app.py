import io
import os
import shutil

import cv2
import numpy as np
import pytest

import app as app_module

REAL_WEIGHTS = os.path.join(os.path.dirname(__file__), '..', 'static', 'models', 'plate_detector.pt')
SAMPLE = os.path.join(os.path.dirname(__file__), 'data', 'car.jpg')


@pytest.fixture
def client():
    app_module.app.config['TESTING'] = True
    return app_module.app.test_client()


def plate_image(text='AB12CDE'):
    """A white plate with black text, as a BGR array."""
    img = np.full((120, 520, 3), 255, np.uint8)
    cv2.putText(img, text, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)
    return img


def png_bytes(img):
    ok, buf = cv2.imencode('.png', img)
    assert ok
    return io.BytesIO(buf.tobytes())


def post(client, url, img):
    data = {'input_img': (png_bytes(img), 'car.png')}
    return client.post(url, data=data, content_type='multipart/form-data')


class FakeBoxes:
    def __init__(self, cls, xyxy, conf=None):
        import torch
        self.cls = torch.tensor(cls, dtype=torch.float32)
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor(conf if conf is not None else [0.9] * len(cls), dtype=torch.float32)


class FakeResult:
    def __init__(self, cls, xyxy, conf=None):
        self.boxes = FakeBoxes(cls, xyxy, conf)


def fake_model(cls, xyxy, conf=None):
    return lambda image, conf_=None, verbose=False, **kw: [FakeResult(cls, xyxy, conf)]


def use_model(monkeypatch, *args):
    monkeypatch.setattr(app_module, 'get_model', lambda: fake_model(*args))


# --- routes ------------------------------------------------------------------

def test_index(client):
    res = client.get('/')
    assert res.status_code == 200
    assert b'input_img' in res.data


@pytest.mark.parametrize('url', ['/upload', '/api/detect'])
def test_upload_without_file(client, url):
    res = client.post(url, data={})
    assert res.status_code == 400
    assert b'choose an image' in res.data


@pytest.mark.parametrize('url', ['/upload', '/api/detect'])
def test_upload_not_an_image(client, url):
    data = {'input_img': (io.BytesIO(b'not an image'), 'x.jpg')}
    res = client.post(url, data=data, content_type='multipart/form-data')
    assert res.status_code == 400
    assert b'not a readable image' in res.data


def test_missing_weights_reports_clear_error(client, monkeypatch, tmp_path):
    monkeypatch.setitem(app_module.app.config, 'PLATE_MODEL_PATH', str(tmp_path / 'none.pt'))
    monkeypatch.setattr(app_module, '_LEGACY_MODEL_PATH', str(tmp_path / 'none2.pt'))
    app_module.get_model.cache_clear()
    res = post(client, '/upload', plate_image())
    app_module.get_model.cache_clear()
    assert res.status_code == 500
    assert b'weights not found' in res.data


def test_no_plates_found(client, monkeypatch):
    use_model(monkeypatch, [], [])
    res = post(client, '/upload', plate_image())
    assert res.status_code == 200
    assert b'No number plate found in this photo.' in res.data
    assert post(client, '/api/detect', plate_image()).get_json() == {'plates': []}


# --- detection ---------------------------------------------------------------

def test_detect_plates_crops_each_plate_once_and_clips(monkeypatch):
    img = np.zeros((100, 200, 3), np.uint8)
    # two plates (one running past the image edge) and one unrelated class
    use_model(monkeypatch, [0, 2, 0], [[10, 10, 50, 30], [0, 0, 5, 5], [150, 80, 260, 140]])
    plates = app_module.detect_plates(img)
    assert [p['box'] for p in plates] == [(10, 10, 50, 30), (150, 80, 200, 100)]
    assert [p['crop'].shape[:2] for p in plates] == [(20, 40), (20, 50)]


def test_detect_plates_handles_crops_larger_than_640(monkeypatch):
    img = np.zeros((900, 1200, 3), np.uint8)
    use_model(monkeypatch, [0], [[0, 0, 1000, 800]])
    assert app_module.detect_plates(img)[0]['crop'].shape[:2] == (800, 1000)


def test_plate_off_vehicle_is_dropped(monkeypatch):
    img = np.zeros((400, 600, 3), np.uint8)
    # vehicle on the left; one plate on it, one "plate" (a sign) far right
    use_model(monkeypatch, [1, 0, 0], [[0, 100, 300, 400], [100, 300, 180, 330], [500, 20, 580, 60]])
    assert [p['box'] for p in app_module.detect_plates(img, require_vehicle=True)] == [(100, 300, 180, 330)]
    assert len(app_module.detect_plates(img, require_vehicle=False)) == 2
    assert len(app_module.detect_plates(img)) == 2      # the filter is off by default


def test_plates_kept_when_no_vehicle_detected(monkeypatch):
    img = np.zeros((100, 200, 3), np.uint8)
    use_model(monkeypatch, [0], [[10, 10, 190, 90]])  # plate close-up, no vehicle
    assert len(app_module.detect_plates(img)) == 1


def test_low_confidence_plates_dropped(monkeypatch):
    img = np.zeros((100, 200, 3), np.uint8)
    use_model(monkeypatch, [0, 0], [[10, 10, 50, 30], [100, 10, 150, 30]], [0.9, 0.3])
    monkeypatch.setitem(app_module.app.config, 'DETECTION_CONFIDENCE', 0.35)
    assert [p['confidence'] for p in app_module.detect_plates(img)] == [pytest.approx(0.9)]


# --- OCR and output ----------------------------------------------------------

def test_uncertain_readings_are_flagged(client, monkeypatch):
    img = plate_image()
    h, w = img.shape[:2]
    use_model(monkeypatch, [0, 0, 0], [[0, 0, w // 3, h], [w // 3, 0, 2 * w // 3, h], [2 * w // 3, 0, w, h]])
    readings = iter([
        app_module._reading('AB12', 0.95, 'Germany'),            # confident
        app_module._reading('XY9', 0.2),                         # low confidence
        app_module._reading('552URC', 0.99, None, ['552VRC']),   # models disagree
    ])
    monkeypatch.setattr(app_module, 'read_plate', lambda crop: next(readings))
    plates = post(client, '/api/detect', img).get_json()['plates']
    assert [(p['text'], p['uncertain']) for p in plates] == [('AB12', False), ('XY9', True), ('552URC', True)]
    assert plates[2]['alternatives'] == ['552VRC']
    assert set(plates[0]) == {'text', 'alternatives', 'region', 'vehicle', 'detection_confidence', 'ocr_confidence',
                              'uncertain', 'box'}
    assert plates[0]['region'] == 'Germany'


@pytest.mark.skipif(shutil.which('tesseract') is None, reason='tesseract not installed')
def test_tesseract_engine_reads_synthetic_plate(client, monkeypatch):
    # The default engine is checked on a real photo below.
    pytest.importorskip('pytesseract')
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', 'tesseract')
    monkeypatch.setitem(app_module.app.config, 'OCR_PAD', 0.0)
    img = plate_image('AB12CDE')
    h, w = img.shape[:2]
    use_model(monkeypatch, [0], [[0, 0, w, h]])
    res = post(client, '/upload', img)
    assert res.status_code == 200
    assert b'AB12CDE' in res.data
    assert b'data:image/jpeg;base64,' in res.data


@pytest.mark.skipif(not os.path.exists(REAL_WEIGHTS), reason='trained weights not present')
def test_real_model_finds_and_reads_plate(client):
    app_module.get_model.cache_clear()
    with open(SAMPLE, 'rb') as f:
        res = client.post('/upload', data={'input_img': (f, 'car.jpg')}, content_type='multipart/form-data')
    assert res.status_code == 200
    assert b'FAG643' in res.data  # plate text in tests/data/car.jpg
    assert b'data:image/jpeg;base64,' in res.data
    with open(SAMPLE, 'rb') as f:
        res = client.post('/api/detect', data={'input_img': (f, 'car.jpg')}, content_type='multipart/form-data')
    plates = res.get_json()['plates']
    assert [p['text'] for p in plates] == ['FAG643']
    assert not plates[0]['uncertain']


@pytest.mark.parametrize('engine', ['fast-plate-ocr', 'easyocr'])
def test_ocr_engines_read_real_plate(monkeypatch, engine):
    if engine == 'easyocr':
        pytest.importorskip('easyocr')
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', engine)
    monkeypatch.setitem(app_module.app.config, 'OCR_PAD', 0.05 if engine == 'fast-plate-ocr' else 0.0)
    image = cv2.imread(SAMPLE)
    reading = app_module.read_plate(app_module.plate_crop(image, (158, 173, 305, 274)))
    assert reading['text'] == 'FAG643'
    assert 0 < reading['confidence'] <= 1
    assert reading['alternatives'] == []


INDIA_READER = os.path.join(os.path.dirname(__file__), '..', 'static', 'models', 'plate_reader_india.onnx')


@pytest.mark.skipif(not os.path.exists(INDIA_READER), reason='Indian plate reader not present')
@pytest.mark.parametrize('text', ['MH12AB1234', 'KA05MN6789'])
def test_indian_plates_go_to_the_indian_reader(monkeypatch, text):
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', 'fast-plate-ocr')
    reading = app_module.read_plate(plate_image(text))
    assert (reading['text'], reading['region']) == (text, 'India')
    assert not app_module.is_uncertain(reading)


def test_indian_reader_can_be_disabled(monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', 'fast-plate-ocr')
    monkeypatch.setitem(app_module.app.config, 'PLATE_OCR_INDIA_MODEL', '')
    image = cv2.imread(SAMPLE)
    reading = app_module.read_plate(app_module.plate_crop(image, (158, 173, 305, 274)))
    assert reading['text'] == 'FAG643' and reading['region'] != 'India'
