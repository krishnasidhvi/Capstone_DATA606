"""Build the browser demo's models into web/models/ (run from the repo root).

    python web/build.py

* exports the plate detector to ONNX, with its weights stored as float16
  (half the download) and cast back to float32 inside the graph, so the
  browser computes exactly as in float32;
* copies the fine-tuned Indian reader and downloads the three fast-plate-ocr
  readers the app uses;
* writes web/models/config.json: reader settings and the Indian district
  ranges from plate_formats.py, so the page and the app share one rule;
* copies the sample photo (tests/data/car.jpg) and writes the Hindi
  interface text from i18n.py to hi.json.
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'web', 'models')

import config  # noqa: E402
import plate_formats  # noqa: E402


def weights_as_float16(src, dst):
    """Store large float32 initializers as float16 plus a Cast back to float32."""
    model = onnx.load(src)
    graph = model.graph
    casts = []
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1024:
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + '_fp16')
        graph.initializer.remove(init)
        graph.initializer.append(half)
        casts.append(helper.make_node('Cast', [half.name], [init.name], to=TensorProto.FLOAT,
                                      name=init.name + '_to_fp32'))
    for node in reversed(casts):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def detector():
    from ultralytics import YOLO

    exported = YOLO(os.path.join(ROOT, config.PLATE_MODEL_PATH)).export(format='onnx', imgsz=640, dynamic=True, simplify=True)
    weights_as_float16(exported, os.path.join(OUT, 'plate_detector.onnx'))
    os.remove(exported)


def reader(name):
    """Copy (or download) one fast-plate-ocr reader; returns its settings."""
    if name.endswith('.onnx'):
        model, cfg = os.path.join(ROOT, name), os.path.join(ROOT, name[:-5] + '.yaml')
        key = os.path.basename(name)[:-5]
    else:
        from fast_plate_ocr.inference.hub import download_model
        model, cfg = (str(p) for p in download_model(name))
        key = name
    shutil.copy(model, os.path.join(OUT, key + '.onnx'))
    c = yaml.safe_load(open(cfg))
    assert c['img_height'] == 64 and c['img_width'] == 128 and c['image_color_mode'] == 'rgb'
    assert not c.get('keep_aspect_ratio') and c.get('interpolation', 'linear') == 'linear'
    return {'file': key + '.onnx', 'alphabet': c['alphabet'], 'pad_char': c['pad_char'],
            'slots': c['max_plate_slots'], 'regions': c.get('plate_regions') or []}


def main():
    os.makedirs(OUT, exist_ok=True)
    detector()
    settings = {
        'detector': {'file': 'plate_detector.onnx', 'size': 640, 'plate_class': 0,
                     'min_confidence': config.DETECTION_CONFIDENCE, 'tile': config.TILE_SIZE},
        'india': reader(config.PLATE_OCR_INDIA_MODEL),
        'main': reader(config.PLATE_OCR_MODEL),
        'checks': [reader(m) for m in config.PLATE_OCR_CHECK_MODELS],
        'ocr_pad': config.OCR_PAD,
        'ocr_min_confidence': config.OCR_MIN_CONFIDENCE,
        'auto_max_gap': plate_formats.AUTO_MAX_GAP,
        'districts': plate_formats.INDIAN_DISTRICTS,
    }
    files = [settings['detector']['file']] + [r['file'] for r in [settings['india'], settings['main'], *settings['checks']]]
    digest = hashlib.sha256()
    for f in files:
        digest.update(open(os.path.join(OUT, f), 'rb').read())
    settings['version'] = digest.hexdigest()[:12]   # the page re-downloads models when this changes
    settings['sizes'] = {f: os.path.getsize(os.path.join(OUT, f)) for f in files}
    json.dump(settings, open(os.path.join(OUT, 'config.json'), 'w'), indent=1)
    shutil.copy(os.path.join(ROOT, 'tests', 'data', 'car.jpg'), os.path.join(OUT, 'sample.jpg'))
    import i18n
    json.dump(i18n.HINDI, open(os.path.join(OUT, 'hi.json'), 'w'), ensure_ascii=False)
    for f in sorted(os.listdir(OUT)):
        print(f'{os.path.getsize(os.path.join(OUT, f)) / 1e6:6.1f} MB  web/models/{f}')


if __name__ == '__main__':
    main()
