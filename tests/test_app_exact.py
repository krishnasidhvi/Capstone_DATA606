"""Exact behaviour of app.py's detection, reading and drawing helpers: box edges and boundaries,
tile edges, how duplicate boxes are merged, the settings passed to each model, rounding, and the
pixels of the annotated image. Written for the changes mutation testing (mutmut) makes, such as
`<` for `<=`, `-` for `+` or a different number, which the broader tests in test_app.py,
test_app_paths.py and test_video_tiles.py let through."""
import base64
import io
import sys
import types

import cv2
import numpy as np
import pytest

import app as app_module
from tests.test_app import FakeResult, plate_image

FONT = cv2.FONT_HERSHEY_SIMPLEX


@pytest.fixture
def client():
    return app_module.app.test_client()


# --- how much of one box lies inside another ---------------------------------------------------

def test_inside_is_the_share_of_the_first_box_within_the_second():
    a = (10, 20, 50, 40)                                                   # 40 x 20 = 800
    assert app_module._inside(a, (30, 10, 90, 35)) == pytest.approx(20 * 15 / 800)
    assert app_module._inside(a, (0, 0, 100, 100)) == 1.0
    assert app_module._inside(a, (60, 20, 90, 40)) == 0.0                  # beside it: same rows
    assert app_module._inside(a, (10, 50, 50, 70)) == 0.0                  # below it: same columns
    assert app_module._inside((5, 5, 5, 20), a) == 0.0                     # a box with no area


# --- is a plate on a vehicle? --------------------------------------------------------------------

# Vehicle 200 x 200 at (100, 200): enlarged by 10% (20 px) on every side, and its top quarter
# (windscreen and roof, 50 px) left out, a plate's centre must lie in x 80..320, y 230..420.
VEHICLE = (100, 200, 300, 400)


def plate_at(cx, cy):
    return (cx - 11, cy - 5, cx + 11, cy + 5)


@pytest.mark.parametrize('centre, on', [
    ((200, 300), True),
    ((80, 300), True), ((320, 300), True), ((200, 230), True), ((200, 420), True),      # the edges
    ((79, 300), False), ((321, 300), False), ((200, 229), False), ((200, 421), False),  # just off
])
def test_plate_on_vehicle_edges(centre, on):
    assert app_module._on_vehicle(plate_at(*centre), [VEHICLE]) is on


# --- detection: settings, boundaries and the vehicle filter ------------------------------------------

@pytest.fixture
def raw(monkeypatch):
    """A stand-in for _raw_detections: returns `found` and records the confidence asked for."""
    asked = []
    found = []

    def raw_detections(image, conf):
        asked.append(conf)
        return found

    monkeypatch.setattr(app_module, '_raw_detections', raw_detections)
    return found, asked


def test_vehicles_use_the_models_default_threshold_plates_the_setting(raw):
    found, asked = raw
    image = np.zeros((100, 200, 3), np.uint8)
    app_module.detect_plates(image, min_confidence=0.6)
    app_module.detect_plates(image, min_confidence=0.1)
    assert asked == [0.25, 0.1]


def test_a_plate_at_exactly_the_minimum_confidence_is_kept(raw):
    found, _ = raw
    found += [(0, (10, 10, 50, 30), 0.5), (0, (60, 10, 90, 30), 0.49)]
    plates = app_module.detect_plates(np.zeros((100, 200, 3), np.uint8), require_vehicle=False, min_confidence=0.5)
    assert [p['box'] for p in plates] == [(10, 10, 50, 30)]


def test_boxes_with_no_width_or_height_are_skipped(raw):
    found, _ = raw
    found += [(0, (10, 10, 10, 30), 0.9), (0, (20, 10, 40, 10), 0.9), (0, (50, 10, 51, 11), 0.9)]
    plates = app_module.detect_plates(np.zeros((100, 200, 3), np.uint8), require_vehicle=False, min_confidence=0.5)
    assert [p['box'] for p in plates] == [(50, 10, 51, 11)]


def test_require_vehicle_setting_is_the_default(raw, monkeypatch):
    found, _ = raw
    found += [(1, (0, 100, 300, 400), 0.9), (0, (100, 300, 180, 330), 0.9), (0, (500, 20, 580, 60), 0.9)]
    monkeypatch.setitem(app_module.app.config, 'REQUIRE_VEHICLE', True)
    image = np.zeros((400, 600, 3), np.uint8)
    assert [p['box'] for p in app_module.detect_plates(image, min_confidence=0.5)] == [(100, 300, 180, 330)]


# --- tiled detection: which windows, tile edges, merging -------------------------------------------

class Scripted:
    """A stand-in detector that answers by window: 'whole' for the whole image, or a tile's (x, y)
    origin, found from where the tile's pixels sit in the image's memory. Boxes are in window
    coordinates, as the real model gives them."""

    def __init__(self, image, answers):
        self.image, self.answers, self.calls = image, answers, []

    def where(self, window):
        if window.shape == self.image.shape:
            return 'whole'
        start = window.__array_interface__['data'][0] - self.image.__array_interface__['data'][0]
        y, rest = divmod(start, self.image.strides[0])
        return rest // self.image.strides[1], y

    def __call__(self, window, **kwargs):
        where = self.where(window)
        self.calls.append((where, window.shape[:2], kwargs))
        found = self.answers.get(where, [])
        return [FakeResult([f[0] for f in found], [f[1] for f in found] or np.zeros((0, 4)),
                           [f[2] for f in found])]


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'TILE_SIZE', 640)

    def make(size, answers):
        image = np.zeros((size[0], size[1], 3), np.uint8)
        model = Scripted(image, answers)
        monkeypatch.setattr(app_module, 'get_model', lambda: model)
        found = app_module._raw_detections(image, 0.2)
        return sorted((cls, tuple(box)) for cls, box, _ in found), model
    return make


def test_large_images_are_scanned_whole_and_in_four_overlapping_tiles(detector):
    _, model = detector((1000, 1000), {})
    # 640-pixel tiles overlapping by a quarter: origins 0 and 1000 - 640 = 360 on each axis
    assert [(where, shape) for where, shape, _ in model.calls] == [
        ('whole', (1000, 1000)), ((0, 0), (640, 640)), ((360, 0), (640, 640)),
        ((0, 360), (640, 640)), ((360, 360), (640, 640))]
    assert all(kwargs == {'conf': 0.2, 'verbose': False} for _, _, kwargs in model.calls)


@pytest.mark.parametrize('size, windows', [((960, 960), 1), ((961, 400), 3), ((400, 961), 3)])
def test_tiling_starts_above_one_and_a_half_tiles(detector, size, windows):
    _, model = detector(size, {})
    assert len(model.calls) == windows


def test_a_plate_only_a_tile_sees_is_found_in_image_coordinates(detector):
    found, _ = detector((1000, 1000), {(360, 360): [(0, (100, 120, 200, 150), 0.9)]})
    assert found == [(0, (460.0, 480.0, 560.0, 510.0))]


# Each case: the tile that sees a box, the box in tile coordinates, and whether it is kept. A box
# within 2 pixels of a tile edge that is inside the image is cut by that edge, so it is dropped
# (another tile, or the whole image, sees it whole). Tiles at the image's own border keep it.
#   tile (0, 0): left and top edges are the image border; right and bottom are inside the image.
#   tile (360, 0): right edge is the image border (360 + 640 = 1000); left is inside.
#   tile (0, 360): bottom edge is the image border; top is inside.
TILE_EDGE_CASES = [
    ((360, 0), (1.5, 100, 60, 130), False),      # left edge inside the image
    ((360, 0), (2, 100, 60, 130), True),         # 2 px from it: whole
    ((0, 0), (1.5, 100, 60, 130), True),         # left edge is the image border
    ((360, 0), (100, 100, 160, 130), True),      # nowhere near an edge
    ((0, 360), (100, 1.5, 160, 30), False),      # top edge inside the image
    ((0, 360), (100, 2, 160, 30), True),
    ((0, 0), (100, 1.5, 160, 30), True),         # top edge is the image border
    ((0, 360), (100, 100, 160, 130), True),
    ((0, 0), (580, 100, 638.5, 130), False),     # right edge inside the image
    ((0, 0), (580, 100, 638, 130), True),
    ((360, 0), (580, 100, 639.5, 130), True),    # right edge is the image border
    ((0, 0), (100, 100, 300, 130), True),
    ((0, 0), (100, 580, 160, 638.5), False),     # bottom edge inside the image
    ((0, 0), (100, 580, 160, 638), True),
    ((0, 360), (100, 580, 160, 639.5), True),    # bottom edge is the image border
]


@pytest.mark.parametrize('tile, box, kept', TILE_EDGE_CASES)
def test_boxes_cut_by_a_tile_edge_are_dropped(detector, tile, box, kept):
    found, _ = detector((1000, 1000), {tile: [(0, box, 0.9)]})
    x0, y0 = tile
    whole = (0, (box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0))
    assert found == ([whole] if kept else [])


def test_a_cut_box_does_not_hide_the_next_one(detector):
    found, _ = detector((1000, 1000), {(360, 0): [(0, (1, 100, 60, 130), 0.9), (0, (200, 100, 260, 130), 0.8)]})
    assert found == [(0, (560.0, 100.0, 620.0, 130.0))]


def test_without_tiles_every_box_is_returned_as_found(detector):
    # Two overlapping boxes from a single pass are not merged: the model has already done that.
    found, _ = detector((500, 500), {'whole': [(0, (100, 100, 200, 140), 0.9), (0, (120, 100, 220, 140), 0.8)]})
    assert found == [(0, (100.0, 100.0, 200.0, 140.0)), (0, (120.0, 100.0, 220.0, 140.0))]


@pytest.mark.parametrize('boxes, kept', [
    # the same plate seen by the whole image and by a tile: once
    ([(0, (100, 100, 200, 140), 0.9), (0, (100, 100, 200, 140), 0.8)], [0]),
    # overlapping by two thirds (more than half): the more confident one
    ([(0, (100, 100, 200, 140), 0.8), (0, (120, 100, 220, 140), 0.9)], [1]),
    # overlapping a little, side by side, one above the other, close together: all kept
    ([(0, (100, 100, 200, 140), 0.9), (0, (170, 100, 270, 140), 0.8)], [0, 1]),
    ([(0, (100, 100, 200, 140), 0.9), (0, (100, 300, 200, 340), 0.8)], [0, 1]),
    ([(0, (480, 500, 560, 540), 0.9), (0, (575, 500, 630, 540), 0.8)], [0, 1]),
    ([(0, (100, 500, 200, 540), 0.9), (0, (100, 560, 200, 600), 0.8)], [0, 1]),
    # part of a plate inside the whole plate: the more confident of the two, either way round
    ([(0, (100, 100, 200, 140), 0.9), (0, (100, 100, 145, 140), 0.5)], [0]),
    ([(0, (100, 100, 200, 140), 0.5), (0, (100, 100, 145, 140), 0.9)], [1]),
    # exactly 80% of one inside the other is not enough to merge them, either way round
    ([(0, (100, 100, 200, 140), 0.9), (0, (120, 60, 300, 180), 0.5)], [0, 1]),
    ([(0, (100, 100, 200, 140), 0.5), (0, (120, 60, 300, 180), 0.9)], [0, 1]),
    # a plate and a vehicle are merged separately, and both kept
    ([(0, (100, 100, 200, 140), 0.9), (1, (50, 50, 300, 300), 0.8)], [0, 1]),
])
def test_tiled_duplicates_are_merged(detector, boxes, kept):
    # the first box comes from the whole image, the second from the top-left tile
    found, _ = detector((1000, 1000), {'whole': boxes[:1], (0, 0): boxes[1:]})
    assert found == sorted((boxes[i][0], tuple(float(v) for v in boxes[i][1])) for i in kept)


# --- vehicle types ------------------------------------------------------------------------------

@pytest.fixture
def vehicles(monkeypatch):
    """A stand-in vehicle model: (COCO class, box) pairs, and the calls it got."""
    calls = []
    found = []

    def model(image, **kwargs):
        calls.append((image, kwargs))
        return [FakeResult([f[0] for f in found], [f[1] for f in found] or np.zeros((0, 4)))]

    monkeypatch.setattr(app_module, 'get_vehicle_model', lambda: model)
    monkeypatch.setitem(app_module.app.config, 'VEHICLE_TYPE_MODEL', 'yolo26n.pt')
    return found, calls


def test_vehicle_types_asks_for_vehicles_only(vehicles):
    found, calls = vehicles
    image = np.zeros((500, 500, 3), np.uint8)
    app_module.vehicle_types(image, [(10, 10, 50, 30)])
    assert len(calls) == 1 and calls[0][0] is image
    assert calls[0][1] == {'classes': [1, 2, 3, 5, 7], 'conf': 0.3, 'verbose': False}


def test_no_vehicle_model_means_no_types(vehicles, monkeypatch):
    found, calls = vehicles
    monkeypatch.setitem(app_module.app.config, 'VEHICLE_TYPE_MODEL', '')
    assert app_module.vehicle_types(np.zeros((50, 50, 3), np.uint8), [(1, 1, 5, 5), (6, 6, 9, 9)]) == [None, None]
    assert calls == []


@pytest.mark.parametrize('centre, kind', [
    ((200, 300), 'car'), ((100, 300), 'car'), ((300, 300), 'car'), ((200, 200), 'car'), ((200, 400), 'car'),
    ((99, 300), None), ((301, 300), None), ((200, 199), None), ((200, 401), None),
    ((200, 450), None),     # within the car's width, below it
])
def test_vehicle_type_needs_the_plate_centre_inside_the_box(vehicles, centre, kind):
    found, _ = vehicles
    found.append((2, [100, 200, 300, 400]))
    assert app_module.vehicle_types(np.zeros((600, 600, 3), np.uint8), [plate_at(*centre)]) == [kind]


def test_the_smallest_vehicle_by_area_wins(vehicles):
    found, _ = vehicles
    # A bus 400 x 100 (area 40,000) and a car 100 x 300 (area 30,000), both around the plate.
    found += [(5, [1000, 200, 1400, 300]), (2, [1000, 100, 1100, 400])]
    assert app_module.vehicle_types(np.zeros((500, 1500, 3), np.uint8), [plate_at(1050, 250)]) == ['car']
    found[:] = [(5, [1000, 200, 1400, 300]), (2, [1000, 100, 1200, 400])]     # car now 200 x 300
    assert app_module.vehicle_types(np.zeros((500, 1500, 3), np.uint8), [plate_at(1050, 250)]) == ['bus']


# --- the crop handed to OCR ---------------------------------------------------------------------

def numbered(height, width):
    """An image whose every pixel is different, so a crop shows exactly where it was taken."""
    values = np.arange(height * width, dtype=np.int64)
    return np.stack([values % 256, values // 256 % 256, values // 65536], -1).reshape(height, width, 3).astype(np.uint8)


def test_plate_crop_adds_the_margin_on_every_side(monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'OCR_PAD', 0.1)
    image = numbered(300, 400)
    # 100 x 40 plate: 10 px more on the left and right, 4 above and below
    assert np.array_equal(app_module.plate_crop(image, (140, 130, 240, 170)), image[126:174, 130:250])
    # at the corner the margin stops at the image edge
    assert np.array_equal(app_module.plate_crop(image, (2, 1, 52, 21)), image[0:23, 0:57])


# --- reading with fast-plate-ocr models ---------------------------------------------------------------

def test_plate_probabilities_asks_the_model_for_the_right_outputs(monkeypatch):
    import fast_plate_ocr.core.process as process

    resized = []
    monkeypatch.setattr(process, 'resize_image', lambda *args: resized.append(args) or np.zeros((2, 3), np.float32))
    cfg = types.SimpleNamespace(img_height=64, img_width=128, image_color_mode='rgb', keep_aspect_ratio=True,
                                interpolation='linear', max_plate_slots=3)
    runs = []

    class Model:
        def run(self, names, inputs):
            runs.append((names, inputs['input'].shape))
            return [np.arange(12.0)[None], np.array([[0.1, 0.9]])][:len(names)]

    reader = types.SimpleNamespace(config=cfg, model=Model(), plate_output_name='plate', region_output_name='region',
                                   has_region_head=True)
    rgb = np.zeros((20, 60, 3), np.uint8)
    probs, region = app_module.plate_probabilities(reader, rgb)
    assert resized[0][0] is rgb and resized[0][1:] == (64, 128, 'rgb', True, 'linear')
    assert runs == [(['plate', 'region'], (1, 2, 3))]
    assert probs.shape == (3, 4) and region.tolist() == [0.1, 0.9]

    reader.has_region_head = False
    probs, region = app_module.plate_probabilities(reader, rgb)
    assert runs[-1][0] == ['plate'] and region is None


@pytest.fixture
def one_model(monkeypatch):
    """_read_with with a stand-in model: set the region probabilities and what decode returns."""
    cfg = types.SimpleNamespace(alphabet='AB', pad_char='_', plate_regions=['Germany', 'India', 'Spain'])
    monkeypatch.setattr(app_module, 'get_plate_reader', lambda name: types.SimpleNamespace(config=cfg))
    state = {'region_probs': None, 'decoded': ('ab-1', np.array([0.9]), None)}
    decoded = []
    monkeypatch.setattr(app_module, 'plate_probabilities', lambda reader, rgb: ('probs', state['region_probs']))
    monkeypatch.setattr(app_module.plate_formats, 'decode',
                        lambda *args: decoded.append(args) or state['decoded'])
    monkeypatch.setitem(app_module.app.config, 'PLATE_FORMAT', 'auto')
    return state, decoded


def test_read_with_decodes_with_the_plate_format_setting(one_model):
    state, decoded = one_model
    assert app_module._read_with('m', None)[0] == 'AB1'
    assert decoded == [('probs', 'AB', '_', 'auto')]


@pytest.mark.parametrize('region_probs, region', [
    (None, None),                                  # a model without a region head
    (np.array([0.1, 0.8, 0.1]), 'India'),          # 80% sure: used
    (np.array([0.11, 0.79, 0.1]), None),           # less: left out
])
def test_read_with_uses_the_region_head_only_when_sure(one_model, region_probs, region):
    state, _ = one_model
    state['region_probs'] = region_probs
    assert app_module._read_with('m', None)[2] == region


def test_a_matched_plate_format_beats_the_region_head(one_model):
    state, _ = one_model
    state['region_probs'] = np.array([0.95, 0.05, 0.0])
    state['decoded'] = ('KA01AB1234', np.array([0.9]), 'India')
    assert app_module._read_with('m', None)[2] == 'India'


# --- EasyOCR, with a stand-in module -------------------------------------------------------------------

def segment(x, top, bottom, width=40):
    return [[x, top], [x + width, top], [x + width, bottom], [x, bottom]]


@pytest.fixture
def easyocr(monkeypatch):
    seen = []

    class Reader:
        found = []

        def __init__(self, *args, **kwargs):
            pass

        def readtext(self, image, allowlist):
            seen.append(image)
            return Reader.found

    monkeypatch.setitem(sys.modules, 'easyocr', types.SimpleNamespace(Reader=Reader))
    app_module.get_reader.cache_clear()
    yield Reader, seen
    app_module.get_reader.cache_clear()


def test_easyocr_gets_the_plate_grey_and_smoothly_enlarged(easyocr):
    Reader, seen = easyocr
    plate = np.random.default_rng(0).integers(0, 256, (20, 50, 3), np.uint8)
    app_module.read_plate_easyocr(plate)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(seen[0], cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC))


def test_easyocr_keeps_text_at_exactly_six_tenths_of_the_tallest(easyocr):
    Reader, _ = easyocr
    Reader.found = [(segment(10, 0, 50), 'AB', 0.9), (segment(60, 0, 30), 'CD', 0.9), (segment(110, 0, 29), 'EF', 0.9)]
    assert app_module.read_plate_easyocr(np.zeros((30, 120, 3), np.uint8))['text'] == 'ABCD'


def test_easyocr_row_order(easyocr):
    Reader, _ = easyocr
    # Tallest text is 50 px high, so a row is 30 px (0.6 x 50): tops at 10 and 40 are different rows.
    Reader.found = [(segment(100, 10, 60), 'AA', 0.9), (segment(10, 40, 90), 'BB', 0.9)]
    assert app_module.read_plate_easyocr(np.zeros((30, 120, 3), np.uint8))['text'] == 'AABB'
    # In one row, left to right by the left edge (not by the text, nor by the right edge).
    Reader.found = [(segment(60, 10, 60, width=20), 'AA', 0.9), (segment(10, 10, 60, width=100), 'ZZ', 0.9)]
    assert app_module.read_plate_easyocr(np.zeros((30, 120, 3), np.uint8))['text'] == 'ZZAA'


# --- Tesseract, with a stand-in module -------------------------------------------------------------

@pytest.fixture
def tesseract(monkeypatch, tmp_path):
    seen = []
    data = {'text': ['AB12'], 'conf': ['90']}

    def image_to_data(img, output_type):
        assert output_type == 'dict'
        seen.append(img)
        return data

    module = types.SimpleNamespace(pytesseract=types.SimpleNamespace(tesseract_cmd='tesseract'),
                                   Output=types.SimpleNamespace(DICT='dict'), image_to_data=image_to_data)
    monkeypatch.setitem(sys.modules, 'pytesseract', module)
    monkeypatch.setitem(app_module.app.config, 'TESSERACT_CMD', '')
    monkeypatch.setattr(app_module, '_BUNDLED_TESSERACT', str(tmp_path / 'none.exe'))
    return seen, data


def test_tesseract_gets_a_grey_image_with_one_pixel_high_specks_removed(tesseract):
    seen, _ = tesseract
    plate = np.zeros((40, 60, 3), np.uint8)
    plate[5, 5:50] = 255             # a line 1 px high: removed
    plate[10:12, 5:50] = 255         # 2 px high: kept as it is
    plate[15:35, 30] = 255           # 1 px wide but tall: kept as it is
    plate[15:35, 40:44] = 255        # a block: kept as it is
    app_module.read_plate_tesseract(plate)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    gray[5] = 0
    # OpenCV's two-pixel kernel also moves everything down one pixel, which does not matter to OCR.
    expected = np.zeros_like(gray)
    expected[1:] = gray[:-1]
    assert np.array_equal(seen[0], expected)


def test_tesseract_keeps_words_with_zero_confidence(tesseract):
    _, data = tesseract
    data['text'], data['conf'] = ['AB', '12', 'X'], ['0', '80', '-1']
    assert app_module.read_plate_tesseract(plate_image()) == app_module._reading('AB12', 0.4)


# --- the whole pipeline and its output -------------------------------------------------------------

def test_analyse_rounds_confidences_to_three_places(monkeypatch):
    image = np.zeros((100, 200, 3), np.uint8)
    seen = []
    monkeypatch.setattr(app_module, 'detect_plates', lambda img: [
        {'box': (10, 10, 50, 30), 'confidence': 0.123456, 'crop': None}])
    monkeypatch.setattr(app_module, 'vehicle_types', lambda img, boxes: seen.append(img) or ['car'])
    monkeypatch.setattr(app_module, 'read_plate', lambda crop: app_module._reading('AB12', 0.987654))
    plate = app_module.analyse(image)[0]
    assert (plate['detection_confidence'], plate['ocr_confidence']) == (0.123, 0.988)
    assert seen[0] is image and plate['vehicle'] == 'car'


def test_reading_at_exactly_the_minimum_confidence_is_certain(monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'OCR_MIN_CONFIDENCE', 0.7)
    assert not app_module.is_uncertain(app_module._reading('AB12', 0.7))
    assert app_module.is_uncertain(app_module._reading('AB12', 0.69))


def decode_uri(uri):
    assert uri.startswith('data:image/jpeg;base64,')
    return base64.b64decode(uri.split(',', 1)[1])


def test_result_images_are_jpeg_at_quality_85():
    image = np.random.default_rng(1).integers(0, 256, (60, 80, 3), np.uint8)
    ok, expected = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert decode_uri(app_module._data_uri(image)) == expected.tobytes()


def test_shrinking_averages_pixels_rather_than_skipping_them():
    # One white column in every eight: averaging 4 columns into 1 keeps some grey; picking pixels
    # (what other resizing methods do at this scale) would lose every white column.
    image = np.zeros((100, 2560, 3), np.uint8)
    image[:, ::8] = 255
    small = cv2.imdecode(np.frombuffer(decode_uri(app_module._data_uri(image, max_side=640)), np.uint8),
                         cv2.IMREAD_COLOR)
    assert small.shape[:2] == (25, 640)
    assert small.mean() > 20


# --- the annotated image, pixel for pixel ---------------------------------------------------------

GREEN, ORANGE = (0, 200, 0), (0, 165, 255)


def drawn(image, box, colour, thickness, label='', at=None):
    """The image as annotate_image should draw it: the box in `colour`, and the label in black on a
    `colour` background, its text starting at at(text width, text height)."""
    out = image.copy()
    cv2.rectangle(out, tuple(box[:2]), tuple(box[2:]), colour, thickness)
    if label:
        scale = thickness / 3
        (tw, th), _ = cv2.getTextSize(label, FONT, scale, thickness)
        tx, ty = at(tw, th)
        cv2.rectangle(out, (tx, ty - th - 6), (tx + tw + 6, ty + 6), colour, -1)
        cv2.putText(out, label, (tx + 3, ty), FONT, scale, (0, 0, 0), thickness)
    return out


def text_height(label, thickness):
    return cv2.getTextSize(label, FONT, thickness / 3, thickness)[0][1]


def test_a_confident_reading_is_green_with_its_label_above_the_box():
    image = np.full((300, 400, 3), 255, np.uint8)               # up to 400 px: lines 2 px thick
    out = app_module.annotate_image(image, [{'box': [50, 100, 250, 160], 'text': 'AB12', 'uncertain': False}])
    assert np.array_equal(out, drawn(image, [50, 100, 250, 160], GREEN, 2, 'AB12', lambda tw, th: (50, 94)))


def test_an_uncertain_reading_is_orange_with_a_question_mark():
    image = np.full((300, 400, 3), 255, np.uint8)
    out = app_module.annotate_image(image, [{'box': [50, 100, 250, 160], 'text': 'AB12', 'uncertain': True}])
    assert np.array_equal(out, drawn(image, [50, 100, 250, 160], ORANGE, 2, 'AB12?', lambda tw, th: (50, 94)))


def test_near_the_top_the_label_goes_below_the_box():
    image = np.full((300, 400, 3), 255, np.uint8)
    th = text_height('AB12', 2)
    for y1, above in ((th + 12, False), (th + 13, True)):        # needs th + 12 px above the box
        box = [50, y1, 250, y1 + 60]
        out = app_module.annotate_image(image, [{'box': box, 'text': 'AB12', 'uncertain': False}])
        at = (lambda tw, th: (50, y1 - 6)) if above else (lambda tw, th: (50, y1 + 60 + th + 6))
        assert np.array_equal(out, drawn(image, box, GREEN, 2, 'AB12', at)), y1


def test_labels_stay_inside_the_image():
    image = np.full((300, 400, 3), 255, np.uint8)
    for box, at in (([350, 100, 395, 160], lambda tw, th: (400 - tw - 6, 94)),     # moved left
                    ([0, 100, 100, 160], lambda tw, th: (0, 94))):                # at the left edge
        out = app_module.annotate_image(image, [{'box': box, 'text': 'AB12', 'uncertain': False}])
        assert np.array_equal(out, drawn(image, box, GREEN, 2, 'AB12', at)), box


def test_lines_get_thicker_on_large_images():
    image = np.full((200, 1400, 3), 255, np.uint8)               # 1400 / 400 = 3.5: lines 4 px thick
    out = app_module.annotate_image(image, [{'box': [100, 100, 300, 160], 'text': 'AB12', 'uncertain': False}])
    assert np.array_equal(out, drawn(image, [100, 100, 300, 160], GREEN, 4, 'AB12', lambda tw, th: (100, 94)))


# --- uploads and the rate limit ---------------------------------------------------------------------

def test_upload_errors_are_worded_exactly(client):
    assert client.post('/api/detect', data={}).get_json() == {'error': 'Please choose an image to upload.'}
    no_name = {'input_img': (io.BytesIO(b'\x89PNG'), '')}
    res = client.post('/api/detect', data=no_name, content_type='multipart/form-data')
    assert res.get_json() == {'error': 'Please choose an image to upload.'}
    bad = {'input_img': (io.BytesIO(b'not an image'), 'x.jpg')}
    res = client.post('/api/detect', data=bad, content_type='multipart/form-data')
    assert res.get_json() == {'error': 'That file is not a readable image.'}


def test_uploads_are_read_in_colour(client, monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, 'analyse', lambda image: seen.append(image.shape) or [])
    gray = np.full((30, 40), 128, np.uint8)
    ok, buf = cv2.imencode('.png', gray)
    client.post('/api/detect', data={'input_img': (io.BytesIO(buf.tobytes()), 'g.png')},
                content_type='multipart/form-data')
    assert seen == [(30, 40, 3)]


def test_a_request_exactly_a_minute_old_still_counts(client, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(app_module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setitem(app_module.app.config, 'RATE_LIMIT_PER_MINUTE', 1)
    codes = []
    for t in (1000, 1060, 1121):     # at 1060 the first is exactly 60 s old; at 1121 both are older
        clock[0] = t
        codes.append(client.post('/api/detect', data={}).status_code)
    assert codes == [400, 429, 400]
