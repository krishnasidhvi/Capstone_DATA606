"""evaluate.py: the scoring helpers, and every report run on tiny generated datasets with a stand-in
detector and reader (keyed by image size), so the printed figures can be checked by hand."""
import json
import os
import runpy
import sys

import cv2
import numpy as np
import pytest

import app as app_module
import evaluate
import train_plate_detector
import train_plate_reader


# --- helpers -------------------------------------------------------------------------------

def test_iou():
    assert evaluate.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert evaluate.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert evaluate.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert evaluate.iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0          # empty boxes, no division by zero


@pytest.mark.parametrize('a, b, d', [('', '', 0), ('KA01', '', 4), ('', 'AB', 2), ('KA01AB1234', 'KA01AB1234', 0),
                                     ('KA01AB1234', 'KA01A81234', 1), ('KA01AB1234', 'KA0AB1234', 1),
                                     ('MH12', 'HM12', 2), ('kitten', 'sitting', 3)])
def test_levenshtein(a, b, d):
    assert evaluate.levenshtein(a, b) == d == evaluate.levenshtein(b, a)


def test_char_errors_use_the_closest_accepted_reading():
    assert evaluate.char_errors('552URC', ['552VRC', '552URC']) == (0, 6)
    assert evaluate.char_errors('ABC', ['ABCD', 'XYZXYZ']) == (1, 4)


def test_gt_boxes_read_yolo_labels_for_plates_only(tmp_path):
    os.makedirs(tmp_path / 'test' / 'images')
    os.makedirs(tmp_path / 'test' / 'labels')
    (tmp_path / 'test' / 'labels' / 'car.txt').write_text('0 0.5 0.5 0.2 0.1\n\n1 0.5 0.5 1 1\n0 0.25 0.75 0.1 0.2\n')
    boxes = evaluate.gt_plate_boxes(str(tmp_path / 'test' / 'images' / 'car.jpg'), (100, 200, 3))
    assert boxes == [(80, 45, 120, 55), (40, 65, 60, 85)]


def test_match_pairs_the_most_confident_first_and_each_box_once():
    gts = [(0, 0, 10, 10), (100, 0, 110, 10)]
    preds = [{'box': (1, 0, 11, 10), 'confidence': 0.5},       # overlaps the first box well
             {'box': (0, 0, 10, 10), 'confidence': 0.9},       # exact, and more confident: wins it
             {'box': (50, 0, 60, 10), 'confidence': 0.99},     # overlaps nothing
             {'box': (100, 0, 114, 10), 'confidence': 0.4}]    # IoU 0.71 with the second
    assert evaluate.match(preds, gts) == {1: 0, 3: 1}
    assert evaluate.match(preds, gts, thr=0.8) == {1: 0}
    assert evaluate.match([], gts) == {} and evaluate.match(preds, []) == {}


# --- the reports, with stand-ins ---------------------------------------------------------------

class Stand:
    """A stand-in detector and reader. Detections are looked up by image size; plate_crop
    passes the box through, so readings are looked up by box (or by crop height for crops)."""

    def __init__(self, monkeypatch):
        self.detections = {}   # (h, w) -> [(box, confidence)]
        self.readings = {}     # box or crop height -> (text, confidence)
        monkeypatch.setattr(app_module, 'detect_plates', self.detect)
        monkeypatch.setattr(app_module, 'plate_crop', lambda image, box: tuple(int(v) for v in box))
        monkeypatch.setattr(app_module, 'read_plate', self.read)
        for key in ('OCR_ENGINE', 'OCR_PAD', 'OCR_MIN_CONFIDENCE', 'TILE_SIZE'):
            monkeypatch.setitem(app_module.app.config, key, app_module.app.config[key])
        monkeypatch.setitem(app_module.app.config, 'OCR_MIN_CONFIDENCE', 0.7)
        monkeypatch.setitem(app_module.app.config, 'DETECTION_CONFIDENCE', 0.35)

    def detect(self, image, require_vehicle=None, min_confidence=None):
        if min_confidence is None:
            min_confidence = app_module.app.config['DETECTION_CONFIDENCE']
        found = self.detections.get(image.shape[:2], [])
        if callable(found):
            found = found()
        return [{'box': b, 'confidence': c} for b, c in found if c >= min_confidence]

    def read(self, crop):
        key = crop if isinstance(crop, tuple) else crop.shape[0]
        text, conf = self.readings.get(key, ('', 0.0))
        return app_module._reading(text, conf)


@pytest.fixture
def stand(monkeypatch):
    return Stand(monkeypatch)


def image(path, h, w):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 128, np.uint8))
    return str(path)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """One labelled test photo (100 x 200) with two plates and a vehicle, and the text labels."""
    data = tmp_path / 'plates'
    path = image(data / 'test' / 'images' / 'a.jpg', 100, 200)
    os.makedirs(data / 'test' / 'labels')
    (data / 'test' / 'labels' / 'a.txt').write_text('0 0.175 0.2 0.25 0.2\n0 0.65 0.65 0.3 0.3\n1 0.5 0.5 0.9 0.9\n')
    (data / 'data.yaml').write_text('nc: 2\n')
    a, b = evaluate.gt_plate_boxes(path, (100, 200))
    os.makedirs(tmp_path / 'benchmark')
    labels = [{'split': 'test', 'image': 'a.jpg', 'box': list(a), 'text': ['KA01AB1234']},
              {'split': 'test', 'image': 'a.jpg', 'box': list(b), 'text': ['MH12AB1234']},
              {'split': 'valid', 'image': 'z.jpg', 'box': [0, 0, 1, 1], 'text': []}]   # no text: skipped
    (tmp_path / 'benchmark' / 'plate_text.json').write_text(json.dumps({'plates': labels}))
    monkeypatch.setattr(evaluate, 'ROOT', str(tmp_path))
    return data, a, b


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', *args])
    evaluate.main()


def test_main_report(dataset, stand, monkeypatch, capsys):
    data, a, b = dataset
    # plate a is found; a sign is found with low confidence; plate b is missed
    stand.detections[(100, 200)] = [(a, 0.9), ((150, 0, 190, 20), 0.3)]
    stand.readings[a] = ('KA01AB1234', 0.95)        # right and confident
    stand.readings[b] = ('MH12AB1235', 0.3)         # one character wrong, and flagged
    run(monkeypatch, '--data-dir', str(data))
    out = capsys.readouterr().out
    assert 'Split: test   OCR engine:' in out
    assert 'YOLO default (conf 0.25)         precision 0.500  recall 0.500  (TP 1, FP 1, FN 1)' in out
    assert 'conf 0.35 (app)                  precision 1.000  recall 0.500  (TP 1, FP 0, FN 1)' in out
    assert 'conf 0.35 + on-vehicle filter    precision 1.000  recall 0.500' in out
    assert 'OCR on 2 labelled plates' in out
    assert 'exact plate accuracy  0.500  (1/2)' in out
    assert 'character accuracy    0.950' in out                  # 1 wrong of 20
    assert 'End to end (detected and read correctly)  0.500  (1/2)' in out
    assert 'flagged 1/2 readings, catching 1 of 1 wrong readings' in out
    assert 'unflagged readings exactly right: 1.000  (1/1)' in out
    assert 'Independent' not in out and 'Indian plates' not in out


def test_engine_choice_sets_its_padding_and_cut_off(dataset, stand, monkeypatch, capsys):
    data, a, b = dataset
    stand.readings[a] = stand.readings[b] = ('XX', 0.6)
    run(monkeypatch, '--data-dir', str(data), '--ocr-engine', 'easyocr')
    cfg = app_module.app.config
    assert (cfg['OCR_ENGINE'], cfg['OCR_PAD'], cfg['OCR_MIN_CONFIDENCE']) == ('easyocr', 0.0, 0.5)
    out = capsys.readouterr().out
    assert 'OCR engine: easyocr' in out
    assert 'flagged 0/2 readings, catching 0 of 2 wrong readings' in out      # 0.6 passes easyocr's 0.5
    run(monkeypatch, '--data-dir', str(data), '--ocr-engine', 'fast-plate-ocr')
    assert (cfg['OCR_PAD'], cfg['OCR_MIN_CONFIDENCE']) == (0.05, 0.7)
    assert 'flagged 2/2 readings, catching 2 of 2 wrong' in capsys.readouterr().out


def test_all_splits_and_downloading_a_missing_dataset(dataset, stand, monkeypatch, capsys, tmp_path):
    data, a, b = dataset
    os.remove(data / 'data.yaml')
    downloads = []
    monkeypatch.setattr(train_plate_detector, 'download_dataset',
                        lambda: downloads.append(1) or (data / 'data.yaml').write_text('nc: 2\n'))
    image(data / 'valid' / 'images' / 'v.jpg', 50, 50)
    os.makedirs(data / 'valid' / 'labels')
    (data / 'valid' / 'labels' / 'v.txt').write_text('0 0.5 0.5 0.5 0.5\n')     # a plate with no text label
    run(monkeypatch, '--data-dir', str(data), '--split', 'all')
    out = capsys.readouterr().out
    assert downloads == [1]
    assert 'Split: all' in out and 'recall 0.000  (TP 0, FP 0, FN 3)' in out    # 2 test + 1 valid plate
    assert 'OCR on 2 labelled plates' in out                    # the valid plate has no text label
    run(monkeypatch, '--data-dir', str(data))
    assert downloads == [1]                                     # not downloaded again


@pytest.fixture
def extra(tmp_path, monkeypatch):
    """The other dataset's test split: COCO labels, photos of distinct sizes."""
    test_dir = tmp_path / 'extra' / 'test'
    images, annotations = [], []

    def add(name, h, w, boxes):
        image(test_dir / name, h, w)
        images.append({'id': len(images), 'file_name': name, 'width': w, 'height': h})
        annotations.extend({'image_id': images[-1]['id'], 'bbox': [x1, y1, x2 - x1, y2 - y1]}
                           for x1, y1, x2, y2 in boxes)

    def write():
        os.makedirs(test_dir, exist_ok=True)
        (test_dir / '_annotations.coco.json').write_text(json.dumps({'images': images, 'annotations': annotations}))

    calls = []
    monkeypatch.setattr(train_plate_detector, 'download_extra_dataset',
                        lambda splits: calls.append(list(splits)) or str(tmp_path / 'extra'))
    return add, write, calls


def test_independent_checks(dataset, stand, extra, monkeypatch, capsys, tmp_path):
    data, a, b = dataset
    add, write, calls = extra
    add('one.jpg', 60, 80, [(10, 10, 40, 20)])
    add('two.jpg', 70, 80, [(5, 5, 30, 15), (40, 40, 70, 50)])
    add('none.jpg', 80, 80, [])
    write()
    stand.detections[(60, 80)] = [((10, 10, 40, 20), 0.9)]                  # found
    stand.detections[(70, 80)] = [((5, 5, 30, 15), 0.8)]                    # one of two found
    stand.detections[(80, 80)] = [((0, 0, 10, 10), 0.9)]                    # a false plate
    (tmp_path / 'benchmark' / 'plate_text_independent.json').write_text(json.dumps({'plates': [
        {'image': 'one.jpg', 'box': [10, 10, 40, 20], 'text': ['AB123']},
        {'image': 'two.jpg', 'box': [5, 5, 30, 15], 'text': ['CD456', 'CD4S6']},
    ]}))
    stand.readings[(10, 10, 40, 20)] = ('AB128', 0.5)       # wrong, flagged
    stand.readings[(5, 5, 30, 15)] = ('CD4S6', 0.9)         # an accepted variant
    run(monkeypatch, '--data-dir', str(data), '--independent')
    out = capsys.readouterr().out
    assert calls == [['test'], ['test']]
    assert 'Independent OCR check on 2 plates' in out
    assert 'exact plate accuracy  0.500  (1/2)' in out.split('Independent OCR')[1]
    assert 'character accuracy    0.900' in out                             # 1 wrong of 10
    assert 'flagged uncertain 1/2, catching 1 of 1 wrong readings' in out
    assert 'Independent detection check on 3 photos' in out
    assert 'precision 0.667  recall 0.667  (TP 2, FP 1, FN 1)' in out


def test_tiled_detection_on_mosaics(dataset, stand, extra, monkeypatch, capsys):
    data, a, b = dataset
    add, write, _ = extra
    for k in range(17):                                   # 16 make one mosaic; the 17th is left over
        add(f'p{k}.jpg', 303, 472, [(100, 100, 160, 120)])
    add('odd.jpg', 300, 400, [(0, 0, 10, 10)])            # another size: not used
    write()
    # in the mosaic, plate k sits in row k // 4 and column k % 4
    mosaic_boxes = [(100 + q * 472, 100 + r * 303, 160 + q * 472, 120 + r * 303) for r in range(4) for q in range(4)]
    # with tiles every plate is found; on the whole frame only the top row
    stand.detections[(1212, 1888)] = lambda: [(box, 0.9) for box in
                                              (mosaic_boxes if app_module.app.config['TILE_SIZE'] else mosaic_boxes[:4])]
    app_module.app.config['TILE_SIZE'] = 800
    run(monkeypatch, '--data-dir', str(data), '--tiles')
    out = capsys.readouterr().out
    assert 'Large frames: 1 mosaics of 1888 x 1212 with 16 plates' in out
    assert 'whole frame only   precision 1.000  recall 0.250' in out
    assert 'tiles of 800 px    precision 1.000  recall 1.000' in out
    assert app_module.app.config['TILE_SIZE'] == 800                     # put back afterwards

    app_module.app.config['TILE_SIZE'] = 0                               # tiling off in the app: 640 is tried
    run(monkeypatch, '--data-dir', str(data), '--tiles')
    assert 'tiles of 640 px' in capsys.readouterr().out
    assert app_module.app.config['TILE_SIZE'] == 0


@pytest.fixture
def indian_plates(tmp_path, monkeypatch):
    crops = []
    for n, text in enumerate(['KA01AB1234', 'MH12CD5678']):
        crops.append((image(tmp_path / 'india' / f'{n}.png', 30, 120), text))
    monkeypatch.setattr(train_plate_reader, 'indian_splits', lambda: {'train': [], 'valid': [], 'test': crops})
    return crops


def test_indian_plates_as_photographed_and_blurred(dataset, stand, indian_plates, monkeypatch, capsys):
    data, *_ = dataset
    # by crop height: 30 as photographed, 80 when shrunk to 20 px (x 4), 56 at 14 px
    stand.readings[30] = ('KA01AB1234', 0.9)       # right for the first plate, wrong for the second
    stand.readings[80] = ('KA01AB1234', 0.4)
    run(monkeypatch, '--data-dir', str(data), '--india')
    out = capsys.readouterr().out
    assert 'Indian plates: 2 test crops of 2 plates' in out
    assert 'as photographed        0.500  (1/2); flagged uncertain 0, catching 0 of 1 wrong' in out
    assert '20 px tall, blurred    0.500  (1/2); flagged uncertain 2, catching 1 of 1 wrong' in out
    assert '14 px tall, blurred    0.000  (0/2); flagged uncertain 2, catching 2 of 2 wrong' in out


def test_video_vote_over_simulated_frames(dataset, stand, indian_plates, monkeypatch, capsys):
    data, *_ = dataset
    # Frames are read plate by plate, 8 each, first at about 20 px tall, then at about 16 px.
    # At 20 px: the first plate's first two frames are misread, the second plate is always right;
    # at 16 px nothing is read.
    script = (['KA01AB1284'] * 2 + ['KA01AB1234'] * 6 + ['MH12CD5678'] * 8 + [''] * 16)
    heights = []

    def read(crop):
        if isinstance(crop, tuple):                      # a labelled box from the main report
            return stand.read(crop)
        heights.append(crop.shape[0])
        return app_module._reading(script[len(heights) - 1], 0.9)

    monkeypatch.setattr(app_module, 'read_plate', read)
    run(monkeypatch, '--data-dir', str(data), '--video')
    out = capsys.readouterr().out
    assert 'Simulated video, 2 Indian test plates x 8 frames' in out
    assert 'about 20 px tall: one frame 0.875, vote over 8 frames 1.000' in out   # the vote fixes the misreads
    assert 'about 16 px tall: one frame 0.000, vote over 8 frames 0.000' in out
    # each frame is shrunk to the size +-1 px, then scaled up 4 times
    assert set(heights[:16]) <= {76, 80, 84} and set(heights[16:]) <= {60, 64, 68} and len(heights) == 32
    assert len(set(heights)) > 2                                     # the sizes vary


def test_photos_without_text_labels_are_reported_not_divided_by_zero(dataset, stand, monkeypatch, capsys, tmp_path):
    data, *_ = dataset
    (tmp_path / 'benchmark' / 'plate_text.json').write_text(json.dumps({'plates': []}))
    run(monkeypatch, '--data-dir', str(data))
    out = capsys.readouterr().out
    assert 'recall 0.000  (TP 0, FP 0, FN 2)' in out
    assert 'No plates with text labels' in out and 'OCR on' not in out


def test_running_evaluate_py_as_a_program(dataset, stand, monkeypatch, capsys):
    # a fresh copy of evaluate.py uses the real benchmark labels, which do not cover this photo
    data, *_ = dataset
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--data-dir', str(data)])
    runpy.run_path(evaluate.__file__, run_name='__main__')
    out = capsys.readouterr().out
    assert 'Plate detection (IoU >= 0.5)' in out and 'No plates with text labels' in out
