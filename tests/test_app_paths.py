"""app.py paths the other tests do not reach: the EasyOCR and Tesseract readers (with stand-ins, so
they run without either installed), how fast-plate-ocr readings are combined, legacy model paths,
boxes clipped away, the rate limit window, error answers, image shrinking, running behind a proxy
and starting the server."""
import os
import runpy
import sys
import types

import cv2
import flask
import numpy as np
import pytest

import app as app_module
import config
from tests.test_app import plate_image, post, use_model

APP_PY = os.path.join(os.path.dirname(app_module.__file__), 'app.py')


@pytest.fixture
def client():
    return app_module.app.test_client()


# --- EasyOCR, with a stand-in module -------------------------------------------------------

def box(x, top, bottom, width=40):
    return [[x, top], [x + width, top], [x + width, bottom], [x, bottom]]


@pytest.fixture
def easyocr(monkeypatch):
    calls = {}

    class Reader:
        found = []

        def __init__(self, languages, gpu, verbose):
            calls['init'] = (languages, gpu, verbose)

        def readtext(self, image, allowlist):
            calls.setdefault('readtext', []).append((image.shape, allowlist))
            return Reader.found

    monkeypatch.setitem(sys.modules, 'easyocr', types.SimpleNamespace(Reader=Reader))
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', 'easyocr')
    app_module.get_reader.cache_clear()
    yield Reader, calls
    app_module.get_reader.cache_clear()


def test_easyocr_rows_are_read_in_order_and_small_print_dropped(easyocr):
    Reader, calls = easyocr
    Reader.found = [
        (box(60, 8, 50), 'cd', 0.8),          # top row, right
        (box(5, 60, 100), '3-45', 0.6),       # bottom row
        (box(10, 10, 50), 'AB 12', 0.9),      # top row, left
        (box(0, 100, 110), 'INDIA', 0.99),    # small print under the plate: dropped
    ]
    reading = app_module.read_plate(np.zeros((30, 120, 3), np.uint8))
    assert reading['text'] == 'AB12CD345'
    assert reading['confidence'] == pytest.approx((0.9 * 4 + 0.8 * 2 + 0.6 * 3) / 9)   # weighted by length
    assert reading['region'] is None and reading['alternatives'] == []
    assert calls['init'] == (['en'], False, False)
    assert calls['readtext'] == [((100, 400), app_module.PLATE_CHARS)]   # grey, scaled to 100 px high

    app_module.read_plate(np.zeros((30, 120, 3), np.uint8))
    assert len(calls['readtext']) == 2 and app_module.get_reader.cache_info().misses == 1   # loaded once


def test_easyocr_with_nothing_found_or_only_symbols(easyocr):
    Reader, _ = easyocr
    Reader.found = []
    assert app_module.read_plate(np.zeros((30, 120, 3), np.uint8)) == app_module._reading()
    Reader.found = [(box(0, 0, 40), '--', 0.9)]
    assert app_module.read_plate(np.zeros((30, 120, 3), np.uint8)) == app_module._reading()


# --- Tesseract, with a stand-in module -----------------------------------------------------

@pytest.fixture
def tesseract(monkeypatch, tmp_path):
    inner = types.SimpleNamespace(tesseract_cmd='tesseract')
    data = {'text': ['', 'AB12', '-', 'CDE', 'ZZ'], 'conf': ['-1', '90', '50', '80', '-1']}
    module = types.SimpleNamespace(pytesseract=inner, Output=types.SimpleNamespace(DICT='dict'),
                                   image_to_data=lambda img, output_type: data)
    monkeypatch.setitem(sys.modules, 'pytesseract', module)
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', 'tesseract')
    monkeypatch.setitem(app_module.app.config, 'TESSERACT_CMD', '')
    monkeypatch.setattr(app_module, '_BUNDLED_TESSERACT', str(tmp_path / 'none.exe'))
    return inner, data


def test_tesseract_keeps_real_words_and_averages_their_confidence(tesseract):
    inner, data = tesseract
    reading = app_module.read_plate(plate_image())
    assert reading == app_module._reading('AB12CDE', 0.85)        # '', '-' and the -1 'ZZ' are left out
    assert inner.tesseract_cmd == 'tesseract'                     # left as found: the one on PATH

    data['text'], data['conf'] = ['', '?'], ['-1', '40']
    assert app_module.read_plate(plate_image()) == app_module._reading()


def test_tesseract_command_from_setting_or_bundled_copy(tesseract, monkeypatch, tmp_path):
    inner, _ = tesseract
    bundled = tmp_path / 'tesseract.exe'
    bundled.write_text('')
    monkeypatch.setattr(app_module, '_BUNDLED_TESSERACT', str(bundled))
    app_module.read_plate(plate_image())
    assert inner.tesseract_cmd == str(bundled)

    monkeypatch.setitem(app_module.app.config, 'TESSERACT_CMD', '/opt/tess/bin/tesseract')
    app_module.read_plate(plate_image())
    assert inner.tesseract_cmd == '/opt/tess/bin/tesseract'      # the setting wins


# --- fast-plate-ocr: how readings are combined -----------------------------------------------

@pytest.fixture
def models(monkeypatch):
    """Stand-in fast-plate-ocr models: name -> (text, per-character probabilities, region)."""
    answers = {}
    read = []

    def read_with(name, rgb):
        read.append(name)
        return answers[name]

    monkeypatch.setattr(app_module, '_read_with', read_with)
    monkeypatch.setitem(app_module.app.config, 'OCR_ENGINE', 'fast-plate-ocr')
    monkeypatch.setitem(app_module.app.config, 'PLATE_OCR_MODEL', 'main')
    monkeypatch.setitem(app_module.app.config, 'PLATE_OCR_CHECK_MODELS', ['check'])
    monkeypatch.setitem(app_module.app.config, 'PLATE_OCR_INDIA_MODEL', 'india')
    monkeypatch.setitem(app_module.app.config, 'PLATE_FORMAT', 'india')
    return answers, read


def test_indian_reading_skips_the_global_models(models):
    answers, read = models
    answers['india'] = ('KA01AB1234', np.array([0.99, 0.8, 0.95]), 'India')
    reading = app_module.read_plate(plate_image())
    assert reading == app_module._reading('KA01AB1234', 0.8, 'India')   # the weakest character decides
    assert read == ['india']


def test_other_plates_use_the_main_model_and_checks(models):
    answers, read = models
    answers['india'] = ('AB12C', np.array([0.9]), None)
    answers['main'] = ('AB12CDE', np.array([0.9, 0.7]), 'Germany')
    answers['check'] = ('AB12CDF', np.array([0.9]), None)
    reading = app_module.read_plate(plate_image())
    assert reading == app_module._reading('AB12CDE', 0.7, 'Germany', ['AB12CDF'])
    assert read == ['india', 'main', 'check']

    answers['check'] = ('AB12CDE', np.array([0.9]), None)           # agreeing checks add nothing
    assert app_module.read_plate(plate_image())['alternatives'] == []


def test_indian_reader_not_used_when_format_is_any(models, monkeypatch):
    answers, read = models
    monkeypatch.setitem(app_module.app.config, 'PLATE_FORMAT', 'any')
    answers['main'] = ('AB12CDE', np.array([]), None)
    answers['check'] = ('', np.array([]), None)                      # an empty check reading is ignored
    assert app_module.read_plate(plate_image()) == app_module._reading('AB12CDE', 0.0)
    assert read == ['main', 'check']


def test_no_text_gives_an_empty_reading(models):
    answers, read = models
    answers['india'] = ('', np.array([]), None)
    answers['main'] = ('', np.array([]), None)
    assert app_module.read_plate(plate_image()) == app_module._reading()
    assert read == ['india', 'main']                                 # checks are not run for nothing


# --- detection ---------------------------------------------------------------------------------

def test_old_misspelled_model_path_is_still_found(monkeypatch, tmp_path):
    legacy = tmp_path / 'plate_detecor.pt'
    monkeypatch.setitem(app_module.app.config, 'PLATE_MODEL_PATH', str(tmp_path / 'plate_detector.pt'))
    monkeypatch.setattr(app_module, '_LEGACY_MODEL_PATH', str(legacy))
    assert app_module.model_path() == str(tmp_path / 'plate_detector.pt')   # neither exists
    legacy.write_bytes(b'')
    assert app_module.model_path() == str(legacy)
    (tmp_path / 'plate_detector.pt').write_bytes(b'')
    assert app_module.model_path() == str(tmp_path / 'plate_detector.pt')   # the right name wins


def test_boxes_outside_the_image_are_skipped(monkeypatch):
    img = plate_image()
    h, w = img.shape[:2]
    use_model(monkeypatch, [0, 0, 0], [[w + 10, 0, w + 60, h], [0, h + 5, 50, h + 40], [10, 10, 100, 60]])
    plates = app_module.detect_plates(img, require_vehicle=False, min_confidence=0.5)
    assert [p['box'] for p in plates] == [(10, 10, 100, 60)]


# --- routes ------------------------------------------------------------------------------------

def test_rate_limit_forgets_requests_older_than_a_minute(client, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(app_module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setitem(app_module.app.config, 'RATE_LIMIT_PER_MINUTE', 2)
    codes = []
    # Refused requests count too. At 1020 three came in a minute; by 1081 all of those are over a
    # minute old, so two more are let through before the next is refused.
    for t in (1000, 1010, 1020, 1081, 1090, 1091):
        clock[0] = t
        codes.append(client.post('/api/detect', data={}).status_code)
    assert codes == [400, 400, 429, 400, 400, 429]


def test_public_page_rate_limit_answers_in_the_chosen_language(client, monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'RATE_LIMIT_PER_MINUTE', 1)
    assert client.post('/upload', data={}).status_code == 400
    res = client.post('/upload', data={})
    assert res.status_code == 429 and b'Too many requests' in res.data
    client.get('/?lang=hi')
    hindi = app_module.i18n.translate('Too many requests. Please wait a minute and try again.', 'hi')
    assert hindi.encode() in client.post('/upload', data={}).data


def test_api_reports_missing_weights(client, monkeypatch):
    def missing(image):
        raise FileNotFoundError('Plate detector weights not found')

    monkeypatch.setattr(app_module, 'analyse', missing)
    res = post(client, '/api/detect', plate_image())
    assert res.status_code == 500 and res.get_json() == {'error': 'Plate detector weights not found'}


def test_large_result_images_are_shrunk_to_1280_pixels():
    def size(uri):
        import base64
        data = base64.b64decode(uri.split(',', 1)[1])
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    assert size(app_module.annotate(np.zeros((1000, 2560, 3), np.uint8), [])) == (500, 1280)
    assert size(app_module.annotate(np.zeros((300, 400, 3), np.uint8), [])) == (300, 400)
    assert size(app_module._data_uri(np.zeros((1000, 2560, 3), np.uint8))) == (1000, 2560)   # no limit


def test_plates_without_a_reading_are_outlined_but_not_labelled():
    image = np.full((200, 400, 3), 255, np.uint8)
    plate = {'box': [50, 80, 250, 140], 'text': '', 'uncertain': True}
    out = app_module.annotate_image(image, [plate])
    assert tuple(out[80, 150]) == (0, 165, 255)                  # orange box: uncertain
    assert (out[:78] == 255).all()                               # nothing drawn above it: no label
    labelled = app_module.annotate_image(image, [{**plate, 'text': 'AB12'}])
    assert (labelled[:78] != 255).any()                          # with text, the label goes above the box


# --- a fresh copy of app.py: behind a proxy, and started as a program ----------------------------

def fresh_app(monkeypatch, run_name, **settings):
    for name, value in settings.items():
        monkeypatch.setattr(config, name, value)
    return runpy.run_path(APP_PY, run_name=run_name)


def test_behind_a_proxy_the_forwarded_client_address_is_used(monkeypatch):
    ns = fresh_app(monkeypatch, 'app_behind_proxy', TRUST_PROXY=True)
    proxied = ns['app']
    proxied.config.update(TESTING=True, RATE_LIMIT_PER_MINUTE=1)
    assert type(proxied.wsgi_app).__name__ == 'ProxyFix'
    client = proxied.test_client()

    def call(address):
        return client.post('/api/detect', data={}, headers={'X-Forwarded-For': address}).status_code

    # every request comes from the proxy, but the limit is per real client
    assert [call('203.0.113.1'), call('203.0.113.1'), call('203.0.113.2')] == [400, 429, 400]
    assert set(ns['_recent']) == {'203.0.113.1', '203.0.113.2'}

    plain = fresh_app(monkeypatch, 'app_direct', TRUST_PROXY=False)['app']
    assert type(plain.wsgi_app).__name__ != 'ProxyFix'


@pytest.mark.parametrize('env, expected', [({}, (5000, False)), ({'PORT': '5001', 'FLASK_DEBUG': '1'}, (5001, True))])
def test_running_app_py_starts_the_server(monkeypatch, env, expected):
    monkeypatch.delenv('PORT', raising=False)
    monkeypatch.delenv('FLASK_DEBUG', raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    started = []
    monkeypatch.setattr(flask.Flask, 'run', lambda self, port, debug: started.append((port, debug)))
    fresh_app(monkeypatch, '__main__')
    assert started == [expected]
