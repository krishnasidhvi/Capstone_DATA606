"""web/build.py, which builds the browser demo's models. It writes into a fake repository in a
temporary folder here, never into web/models/; YOLO and the reader downloads are stand-ins."""
import hashlib
import importlib.util
import json
import os
import runpy
import sys
import types

import cv2
import numpy as np
import pytest

import i18n
import plate_formats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_PY = os.path.join(REPO, 'web', 'build.py')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- web/build.py ------------------------------------------------------------------------------

onnx = pytest.importorskip('onnx')
ort = pytest.importorskip('onnxruntime')
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def tiny_onnx(path, seed=0):
    """y = x @ W + b with a 64 x 32 weight (2048 values: stored as float16) and a 32-value bias (kept)."""
    rng = np.random.default_rng(seed)
    w = numpy_helper.from_array(rng.normal(size=(64, 32)).astype(np.float32), 'W')
    b = numpy_helper.from_array(rng.normal(size=32).astype(np.float32), 'B')
    graph = helper.make_graph(
        [helper.make_node('MatMul', ['x', 'W'], ['xw']), helper.make_node('Add', ['xw', 'B'], ['y'])], 'tiny',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, ['n', 64])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, ['n', 32])], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return str(path)


def run_onnx(path, x):
    return ort.InferenceSession(str(path)).run(['y'], {'x': x})[0]


@pytest.fixture
def build():
    return load(BUILD_PY, 'web_build')


def test_large_weights_are_stored_as_float16_and_cast_back(tmp_path, build):
    src = tiny_onnx(tmp_path / 'model.onnx')
    dst = tmp_path / 'half.onnx'
    build.weights_as_float16(src, str(dst))

    model = onnx.load(str(dst))
    inits = {i.name: i for i in model.graph.initializer}
    assert inits['W_fp16'].data_type == TensorProto.FLOAT16 and 'W' not in inits
    assert inits['B'].data_type == TensorProto.FLOAT                     # small: left as it is
    cast = model.graph.node[0]
    assert (cast.op_type, list(cast.input), list(cast.output)) == ('Cast', ['W_fp16'], ['W'])
    assert os.path.getsize(dst) < 0.6 * os.path.getsize(src)            # about half the download

    x = np.random.default_rng(1).normal(size=(3, 64)).astype(np.float32)
    w = numpy_helper.to_array(onnx.load(src).graph.initializer[0]).astype(np.float16).astype(np.float32)
    b = numpy_helper.to_array(onnx.load(src).graph.initializer[1])
    np.testing.assert_allclose(run_onnx(dst, x), x @ w + b, rtol=1e-5, atol=1e-5)   # exact float32 maths on fp16 weights
    np.testing.assert_allclose(run_onnx(dst, x), run_onnx(src, x), atol=0.05)


READER_YAML = ("max_plate_slots: 10\nalphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'\npad_char: '_'\n"
               "img_height: 64\nimg_width: 128\nkeep_aspect_ratio: false\ninterpolation: linear\n"
               "image_color_mode: rgb\n")


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A repository in tmp_path with the files build.py reads, a stand-in YOLO and stand-in reader downloads."""
    models = tmp_path / 'static' / 'models'
    os.makedirs(models)
    (models / 'plate_detector.pt').write_bytes(b'pt')
    tiny_onnx(models / 'plate_reader_india.onnx', seed=1)
    (models / 'plate_reader_india.yaml').write_text(READER_YAML)
    os.makedirs(tmp_path / 'tests' / 'data')
    cv2.imwrite(str(tmp_path / 'tests' / 'data' / 'car.jpg'), np.zeros((20, 30, 3), np.uint8))

    downloads = []

    def download_model(name):
        downloads.append(name)
        folder = tmp_path / 'hub' / name
        os.makedirs(folder, exist_ok=True)
        tiny_onnx(folder / 'model.onnx', seed=len(downloads) + 1)
        (folder / 'config.yaml').write_text(READER_YAML + "plate_regions: ['India', 'Other']\n")
        return folder / 'model.onnx', folder / 'config.yaml'

    hub = pytest.importorskip('fast_plate_ocr.inference.hub')
    monkeypatch.setattr(hub, 'download_model', download_model)

    exports = []

    class YOLO:
        def __init__(self, path):
            self.path = path

        def export(self, **kwargs):
            exports.append((self.path, kwargs))
            return tiny_onnx(self.path[:-3] + '.onnx', seed=9)

    monkeypatch.setitem(sys.modules, 'ultralytics', types.SimpleNamespace(YOLO=YOLO))
    monkeypatch.setattr(sys, 'path', list(sys.path))                   # build.py adds its repository to it
    return tmp_path, downloads, exports


def point_at(build, root, monkeypatch):
    monkeypatch.setattr(build, 'ROOT', str(root))
    monkeypatch.setattr(build, 'OUT', str(root / 'web' / 'models'))
    os.makedirs(build.OUT, exist_ok=True)


def test_detector_is_exported_then_halved(fake_repo, build, monkeypatch):
    root, _, exports = fake_repo
    point_at(build, root, monkeypatch)
    monkeypatch.setattr(build.config, 'PLATE_MODEL_PATH', 'static/models/plate_detector.pt')
    build.detector()
    assert exports == [(str(root / 'static' / 'models' / 'plate_detector.pt'),
                        {'format': 'onnx', 'imgsz': 640, 'dynamic': True, 'simplify': True})]
    out = root / 'web' / 'models' / 'plate_detector.onnx'
    assert any(i.data_type == TensorProto.FLOAT16 for i in onnx.load(str(out)).graph.initializer)
    assert not os.path.exists(root / 'static' / 'models' / 'plate_detector.onnx')   # the full-size export is removed


def test_readers_are_copied_or_downloaded_with_their_settings(fake_repo, build, monkeypatch):
    root, downloads, _ = fake_repo
    point_at(build, root, monkeypatch)
    india = build.reader('static/models/plate_reader_india.onnx')
    assert india == {'file': 'plate_reader_india.onnx', 'alphabet': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_',
                     'pad_char': '_', 'slots': 10, 'regions': []}
    assert downloads == []
    main = build.reader('cct-s-v2-global-model')
    assert downloads == ['cct-s-v2-global-model']
    assert main['file'] == 'cct-s-v2-global-model.onnx' and main['regions'] == ['India', 'Other']
    for name in ('plate_reader_india.onnx', 'cct-s-v2-global-model.onnx'):
        assert onnx.load(str(root / 'web' / 'models' / name)).graph.name == 'tiny'


@pytest.mark.parametrize('change', ['img_height: 64', 'image_color_mode: rgb', 'keep_aspect_ratio: false',
                                    'interpolation: linear'])
def test_readers_the_page_cannot_feed_are_refused(fake_repo, build, monkeypatch, change):
    # web/pipeline.js resizes to 128 x 64 RGB, stretched, with linear interpolation
    root, _, _ = fake_repo
    point_at(build, root, monkeypatch)
    other = {'img_height: 64': 'img_height: 70', 'image_color_mode: rgb': 'image_color_mode: grayscale',
             'keep_aspect_ratio: false': 'keep_aspect_ratio: true', 'interpolation: linear': 'interpolation: cubic'}
    (root / 'static' / 'models' / 'plate_reader_india.yaml').write_text(READER_YAML.replace(change, other[change]))
    with pytest.raises(AssertionError):
        build.reader('static/models/plate_reader_india.onnx')


def check_built(out, downloads):
    settings = json.load(open(out / 'config.json'))
    files = ['plate_detector.onnx', 'plate_reader_india.onnx', 'cct-s-v2-global-model.onnx',
             'cct-xs-v2-global-model.onnx', 'cct-s-v1-global-model.onnx']
    assert downloads == ['cct-s-v2-global-model', 'cct-xs-v2-global-model', 'cct-s-v1-global-model']
    assert settings['detector']['file'] == files[0] and settings['detector']['size'] == 640
    assert settings['india']['file'] == files[1] and settings['main']['file'] == files[2]
    assert [c['file'] for c in settings['checks']] == files[3:]
    # the page and the app share one rule
    assert settings['districts'] == json.loads(json.dumps(plate_formats.INDIAN_DISTRICTS))
    assert settings['auto_max_gap'] == plate_formats.AUTO_MAX_GAP
    assert settings['sizes'] == {f: os.path.getsize(out / f) for f in files}
    digest = hashlib.sha256(b''.join(open(out / f, 'rb').read() for f in files)).hexdigest()[:12]
    assert settings['version'] == digest
    assert json.load(open(out / 'hi.json', encoding='utf-8')) == i18n.HINDI
    raw = open(out / 'hi.json', encoding='utf-8').read()
    assert '\\u' not in raw and any('\u0900' <= c <= '\u097f' for c in raw)   # written as Hindi, not escaped
    assert cv2.imread(str(out / 'sample.jpg')).shape == (20, 30, 3)
    return settings


def test_main_builds_every_file_and_the_settings(fake_repo, build, monkeypatch, capsys):
    root, downloads, _ = fake_repo
    point_at(build, root, monkeypatch)
    for name, value in [('PLATE_MODEL_PATH', 'static/models/plate_detector.pt'),
                        ('PLATE_OCR_INDIA_MODEL', 'static/models/plate_reader_india.onnx'),
                        ('PLATE_OCR_MODEL', 'cct-s-v2-global-model'),
                        ('PLATE_OCR_CHECK_MODELS', ['cct-xs-v2-global-model', 'cct-s-v1-global-model']),
                        ('DETECTION_CONFIDENCE', 0.35), ('TILE_SIZE', 640), ('OCR_PAD', 0.05),
                        ('OCR_MIN_CONFIDENCE', 0.7)]:
        monkeypatch.setattr(build.config, name, value)
    build.main()
    out = root / 'web' / 'models'
    settings = check_built(out, downloads)
    assert (settings['detector']['min_confidence'], settings['detector']['tile']) == (0.35, 640)
    assert (settings['ocr_pad'], settings['ocr_min_confidence']) == (0.05, 0.7)
    printed = capsys.readouterr().out
    assert 'web/models/config.json' in printed and 'web/models/sample.jpg' in printed

    # a changed model gives a new version, so the page downloads it again
    tiny_onnx(root / 'static' / 'models' / 'plate_reader_india.onnx', seed=42)
    downloads.clear()
    build.main()
    assert json.load(open(out / 'config.json'))['version'] != settings['version']


def test_running_build_py_as_a_program(fake_repo, monkeypatch, capsys):
    # build.py finds the repository from its own __file__. Only that one lookup, made by build.py's
    # top-level code, is sent to the fake repository; runpy and coverage still see the real file.
    root, downloads, _ = fake_repo
    real_abspath = os.path.abspath

    def abspath(p):
        caller = sys._getframe(1).f_code
        if p == BUILD_PY and caller.co_filename == BUILD_PY and caller.co_name == '<module>':
            return str(root / 'web' / 'build.py')
        return real_abspath(p)

    monkeypatch.setattr(os.path, 'abspath', abspath)
    import config
    for name, value in [('PLATE_MODEL_PATH', 'static/models/plate_detector.pt'),
                        ('PLATE_OCR_INDIA_MODEL', 'static/models/plate_reader_india.onnx'),
                        ('PLATE_OCR_MODEL', 'cct-s-v2-global-model'),
                        ('PLATE_OCR_CHECK_MODELS', ['cct-xs-v2-global-model', 'cct-s-v1-global-model'])]:
        monkeypatch.setattr(config, name, value)
    runpy.run_path(BUILD_PY, run_name='__main__')
    check_built(root / 'web' / 'models', downloads)
    assert 'web/models/plate_detector.onnx' in capsys.readouterr().out
