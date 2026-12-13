"""Multi-frame voting and tracking (video.py), tiled detection and vehicle types."""
import numpy as np

import app as app_module
import video
from test_app import FakeResult


# --- voting across frames --------------------------------------------------------------

def test_vote_fixes_single_frame_mistakes():
    readings = [('KA01AB1234', 0.8, 'India'), ('KA01AB1Z34', 0.5, 'India'), ('KA01A81234', 0.6, 'India'),
                ('KA0IAB1234', 0.4, 'India')]
    text, conf, region, agreement = video.vote(readings)
    assert (text, conf, region, agreement) == ('KA01AB1234', 0.8, 'India', 0.25)


def test_vote_prefers_most_supported_length_and_ignores_empty():
    readings = [('AB123', 0.9, None), ('AB1234', 0.6, None), ('AB1234', 0.6, None), ('', 0.0, None)]
    assert video.vote(readings)[0] == 'AB1234'
    assert video.vote([('', 0.0, None)]) == ('', 0.0, None, 0.0)


def test_vote_never_builds_an_impossible_indian_plate():
    # Per-position voting would give 'KA01A1234B'-like mixes; keep the best whole reading instead.
    readings = [('KA01AB1234', 0.9, 'India'), ('KA011B2345', 0.5, 'India'), ('KA011B2345', 0.5, 'India')]
    text = video.vote(readings)[0]
    assert text in {r[0] for r in readings}


def plate(box, text='KA01AB1234', conf=0.9):
    return {'box': box, 'text': text, 'ocr_confidence': conf, 'region': 'India', 'detection_confidence': 0.8,
            'crop': np.zeros((10, 40, 3), np.uint8)}


def test_tracker_follows_moving_plates_and_ends_lost_ones():
    tracker = video.PlateTracker(max_missed=2)
    ended = []
    for f in range(5):     # two plates moving right, far apart
        ended += tracker.update(f, [plate((100 + 5 * f, 100, 200 + 5 * f, 130)),
                                    plate((600 + 5 * f, 300, 700 + 5 * f, 330), 'DL3CAB1234')])
    for f in range(5, 8):  # both leave the picture
        ended += tracker.update(f, [])
    assert sorted(t['text'] for t in ended) == ['DL3CAB1234', 'KA01AB1234']
    assert all(t['frames'] == 5 and t['agreement'] == 1.0 and not t['uncertain'] for t in ended)
    assert tracker.finish() == []


# --- tiled detection ------------------------------------------------------------------------

def bright_box_detector(image, conf=None, verbose=False, **kw):
    """A stand-in detector that 'finds' the white rectangle in whatever window it is given."""
    ys, xs = np.nonzero(image[:, :, 0] > 200)
    if len(xs) == 0:
        return [FakeResult([], np.zeros((0, 4)), [])]
    return [FakeResult([0], [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], [0.9])]


def test_tiles_find_plate_once_across_tile_boundary(monkeypatch):
    monkeypatch.setattr(app_module, 'get_model', lambda: bright_box_detector)
    app_module.app.config['TILE_SIZE'] = 640
    image = np.zeros((1200, 1900, 3), np.uint8)
    image[700:730, 450:530] = 255          # straddles the edge of the first tile column (x=480)
    found = app_module._raw_detections(image, 0.1)
    assert len(found) == 1
    cls, box, _ = found[0]
    assert cls == 0 and np.allclose(box, (450, 700, 530, 730))


def test_tile_origins_cover_the_image():
    starts = app_module._tile_origins(1900, 640, 0.25)
    assert starts[0] == 0 and starts[-1] == 1900 - 640
    assert all(b - a <= 640 for a, b in zip(starts, starts[1:]))
    assert app_module._tile_origins(500, 640, 0.25) == [0]


def test_small_images_are_not_tiled(monkeypatch):
    calls = []
    monkeypatch.setattr(app_module, 'get_model', lambda: lambda img, **kw: calls.append(img.shape) or
                        bright_box_detector(img))
    app_module._raw_detections(np.zeros((480, 640, 3), np.uint8), 0.1)
    assert len(calls) == 1


# --- vehicle types ------------------------------------------------------------------------------

def test_plate_gets_the_smallest_vehicle_around_it(monkeypatch):
    # a bus (class 5) behind a motorcycle (class 3): the plate inside both belongs to the motorcycle
    result = FakeResult([5, 3], [[0, 0, 1000, 800], [400, 300, 600, 700]])
    monkeypatch.setattr(app_module, 'get_vehicle_model', lambda: lambda *a, **kw: [result])
    types = app_module.vehicle_types(np.zeros((800, 1000, 3), np.uint8),
                                     [(480, 600, 520, 620), (100, 100, 150, 120), (1100, 900, 1150, 920)])
    assert types == ['motorcycle', 'bus', None]


def test_tiles_drop_a_partial_box_inside_a_whole_plate(monkeypatch):
    def detector(image, conf=None, verbose=False, **kw):
        boxes = bright_box_detector(image)[0].boxes.xyxy.numpy().tolist()
        if image.shape[1] == 640 and boxes:      # in tiles, also a box on the plate's left half
            x1, y1, x2, y2 = boxes[0]
            boxes.append([x1, y1, (x1 + x2) / 2, y2])
            return [FakeResult([0, 0], boxes, [0.9, 0.5])]
        return [FakeResult([0] * len(boxes), boxes or np.zeros((0, 4)), [0.9] * len(boxes))]
    monkeypatch.setattr(app_module, 'get_model', lambda: detector)
    image = np.zeros((1200, 1900, 3), np.uint8)
    image[300:330, 200:300] = 255
    assert len(app_module._raw_detections(image, 0.1)) == 1
