"""train_plate_detector.py and export_models.py, with a stand-in for ultralytics' YOLO and for the
downloads, so nothing is fetched or trained: the data preparation, file handling and reports are
what is checked."""
import io
import json
import os
import runpy
import sys
import types
import zipfile

import cv2
import numpy as np
import pytest

import export_models
import train_plate_detector as tpd


# --- a stand-in for ultralytics --------------------------------------------------------------

class Tensor:
    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeYOLO:
    """Records what it was asked. Detection results come from FakeYOLO.found(name, image)."""
    made, calls, exports, trains = [], [], [], []
    found = staticmethod(lambda name, image: [])
    export_to = None
    save_dir = None

    def __init__(self, name, task=None):
        self.name, self.task = name, task
        FakeYOLO.made.append((name, task))

    def __call__(self, source, **kwargs):
        FakeYOLO.calls.append((self.name, kwargs))
        images = source if isinstance(source, list) else [source]
        results = []
        for image in images:
            boxes = self.found(self.name, image)   # [(cls, (x1, y1, x2, y2), (cx, cy, w, h) normalised)]
            results.append(types.SimpleNamespace(boxes=types.SimpleNamespace(
                cls=Tensor([b[0] for b in boxes]),
                xyxy=Tensor(np.reshape([b[1] for b in boxes], (-1, 4))),
                xywhn=Tensor(np.reshape([b[2] for b in boxes if b[2]], (-1, 4))))))
        return results

    def export(self, **kwargs):
        FakeYOLO.exports.append(kwargs)
        out = FakeYOLO.export_to
        if kwargs['format'] == 'openvino':
            os.makedirs(out, exist_ok=True)
            open(os.path.join(out, 'model.xml'), 'w').write('<xml/>')
        else:
            open(out, 'wb').write(b'onnx')
        return out

    def train(self, **kwargs):
        FakeYOLO.trains.append(kwargs)
        weights = os.path.join(FakeYOLO.save_dir, 'weights')
        os.makedirs(weights, exist_ok=True)
        open(os.path.join(weights, 'best.pt'), 'wb').write(b'best weights')
        self.trainer = types.SimpleNamespace(save_dir=FakeYOLO.save_dir)


@pytest.fixture
def yolo(monkeypatch):
    for name in ('made', 'calls', 'exports', 'trains'):
        setattr(FakeYOLO, name, [])
    FakeYOLO.found = staticmethod(lambda name, image: [])
    monkeypatch.setitem(sys.modules, 'ultralytics', types.SimpleNamespace(YOLO=FakeYOLO))
    return FakeYOLO


def write_image(path, h=100, w=200):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 90, np.uint8))


# --- train_plate_detector: downloads ------------------------------------------------------------

def zip_bytes(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(tpd, 'DATA_DIR', str(tmp_path / 'plates'))
    monkeypatch.setattr(tpd, 'EXTRA_DIR', str(tmp_path / 'plates_extra'))
    monkeypatch.setattr(tpd, 'MERGED_DIR', str(tmp_path / 'plates_merged'))
    monkeypatch.setattr(tpd, 'OUT_PATH', str(tmp_path / 'models' / 'plate_detector.pt'))
    monkeypatch.setattr(tpd, 'ROOT', str(tmp_path))
    return tmp_path


def test_download_zip_unpacks_into_the_folder(folders, monkeypatch, capsys):
    opened = []

    def urlopen(url):
        opened.append(url)
        return io.BytesIO(zip_bytes({'data.yaml': 'nc: 2\n', 'train/images/a.jpg': b'jpg'}))

    monkeypatch.setattr(tpd.urllib.request, 'urlopen', urlopen)
    assert tpd.download_dataset() == tpd.DATA_DIR
    assert opened == [tpd.DATASET_URL] and 'Downloading' in capsys.readouterr().out
    assert open(os.path.join(tpd.DATA_DIR, 'train', 'images', 'a.jpg'), 'rb').read() == b'jpg'
    tpd.download_dataset()
    assert len(opened) == 1                                        # already there: not fetched again


def test_extra_dataset_downloads_each_missing_split(folders, monkeypatch):
    fetched = []
    monkeypatch.setattr(tpd, '_download_zip', lambda url, dest: fetched.append((url, dest)) or (
        os.makedirs(dest, exist_ok=True), open(os.path.join(dest, '_annotations.coco.json'), 'w').write('{}')))
    assert tpd.download_extra_dataset(['train', 'test']) == tpd.EXTRA_DIR
    assert fetched == [(tpd.EXTRA_URL.format(split='train'), os.path.join(tpd.EXTRA_DIR, 'train')),
                       (tpd.EXTRA_URL.format(split='test'), os.path.join(tpd.EXTRA_DIR, 'test'))]
    tpd.download_extra_dataset(['test', 'valid'])
    assert [d for _, d in fetched[2:]] == [os.path.join(tpd.EXTRA_DIR, 'valid')]


@pytest.mark.parametrize('name, group', [
    ('0a1b2c3d4e5f6789_jpg.rf.abc.jpg', 'openimages'),
    ('xemay123_jpg.rf.abc.jpg', 'xemay'),
    ('CarLongPlate45_jpg.rf.x.jpg', 'CarLongPlate'),
    ('0a1b2c3d4e5f678_jpg.rf.abc.jpg', ''),                         # 15 hex digits is not an Open Images id
])
def test_photos_are_grouped_by_source(name, group):
    assert tpd._group(name) == group


# --- train_plate_detector: the merged dataset ---------------------------------------------------

def test_merged_dataset_caps_groups_and_pseudo_labels_vehicles(folders, yolo, monkeypatch, capsys):
    data, extra = folders / 'plates', folders / 'plates_extra' / 'train'
    for split in ('train', 'valid'):
        write_image(data / split / 'images' / f'{split}.jpg')
        os.makedirs(data / split / 'labels')
        (data / split / 'labels' / f'{split}.txt').write_text('0 0.5 0.5 0.2 0.1\n')
    (data / 'data.yaml').write_text('nc: 2\n')
    images, annotations = [], []
    names = [f'xemay{i}_jpg.rf.a.jpg' for i in range(5)] + ['0a1b2c3d4e5f6789_jpg.rf.a.jpg']
    for i, name in enumerate(names):
        write_image(extra / name, 100, 200)
        images.append({'id': i, 'file_name': name, 'width': 200, 'height': 100})
        annotations.append({'image_id': i, 'bbox': [20, 40, 50, 10]})
    (extra / '_annotations.coco.json').write_text(json.dumps({'images': images, 'annotations': annotations}))
    monkeypatch.setattr(tpd, 'GROUP_CAP', 2)
    monkeypatch.setattr(tpd, 'download_extra_dataset', lambda splits: str(folders / 'plates_extra'))
    yolo.found = staticmethod(lambda name, image: [(2, (0, 0, 1, 1), (0.5, 0.5, 0.8, 0.9))])   # one car each

    yaml_path = tpd.build_merged_dataset(device='cpu')
    merged = folders / 'plates_merged'
    assert yaml_path == str(merged / 'data.yaml')
    train = sorted(os.listdir(merged / 'train' / 'images'))
    assert len(train) == 1 + 2 + 1                                  # Roboflow + 2 of 5 xemay + openimages
    assert 'train.jpg' in train and '0a1b2c3d4e5f6789_jpg.rf.a.jpg' in train
    assert os.listdir(merged / 'valid' / 'images') == ['valid.jpg']
    label = (merged / 'train' / 'labels' / '0a1b2c3d4e5f6789_jpg.rf.a.txt').read_text().splitlines()
    assert label == ['0 0.225000 0.450000 0.250000 0.100000',       # the plate, from COCO pixels
                     '1 0.500000 0.500000 0.800000 0.900000']       # the vehicle, from the labeller
    assert yolo.made == [(tpd.PSEUDO_LABEL_MODEL, None)]
    [(_, kwargs)] = yolo.calls                                      # one batch of 3 photos
    assert kwargs == {'classes': tpd.COCO_VEHICLES, 'conf': 0.4, 'verbose': False, 'device': 'cpu'}
    text = (merged / 'data.yaml').read_text()
    assert 'nc: 2' in text and f"test: {data / 'test' / 'images'}" in text
    assert 'Merged training set: 4 photos' in capsys.readouterr().out

    yolo.made.clear()
    assert tpd.build_merged_dataset() == yaml_path and yolo.made == []   # built once


def test_training_copies_the_best_weights(folders, yolo, monkeypatch, capsys):
    yolo.save_dir = str(folders / 'runs' / 'plates')
    monkeypatch.setattr(tpd, 'download_dataset', lambda: str(folders / 'plates'))
    monkeypatch.setattr(tpd, 'build_merged_dataset', lambda device: f'merged.yaml on {device}')

    monkeypatch.setattr(sys, 'argv', ['train_plate_detector.py', '--epochs', '3', '--no-extra-data', '--device', 'mps'])
    tpd.main()
    [train] = yolo.trains
    assert train['data'] == str(folders / 'plates' / 'data.yaml')
    assert (train['epochs'], train['device'], train['imgsz'], train['project']) == (3, 'mps', 640, str(folders / 'runs'))
    assert yolo.made == [('yolo26s.pt', None)]
    assert open(tpd.OUT_PATH, 'rb').read() == b'best weights'
    assert 'Saved' in capsys.readouterr().out

    monkeypatch.setattr(sys, 'argv', ['train_plate_detector.py', '--model', 'yolo26n.pt', '--device', 'cpu'])
    tpd.main()
    assert yolo.trains[1]['data'] == 'merged.yaml on cpu' and yolo.trains[1]['epochs'] == 25
    assert yolo.made[-1] == ('yolo26n.pt', None)


def test_running_train_plate_detector_py_as_a_program(folders, yolo, monkeypatch):
    # a fresh copy has its own paths, so only the argument check is run
    monkeypatch.setattr(sys, 'argv', ['train_plate_detector.py', '--epochs', 'many'])
    with pytest.raises(SystemExit):
        runpy.run_path(tpd.__file__, run_name='__main__')


# --- export_models ------------------------------------------------------------------------------

def test_calibration_data_is_the_plate_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(tpd, 'download_dataset', lambda: str(tmp_path / 'plates'))
    assert export_models.calibration_data() == str(tmp_path / 'plates' / 'data.yaml')


def test_export_iou():
    assert export_models.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert export_models.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


@pytest.fixture
def export_setup(tmp_path, monkeypatch, yolo):
    out_dir = tmp_path / 'exported'
    monkeypatch.setattr(export_models, 'SOURCE', str(tmp_path / 'plate_detector.pt'))
    monkeypatch.setattr(export_models, 'OUT_DIR', str(out_dir))
    monkeypatch.setattr(export_models, 'ROOT', str(tmp_path))
    monkeypatch.setattr(export_models, 'calibration_data', lambda: 'plates/data.yaml')
    for k in range(3):
        write_image(tmp_path / 'photos' / f'{k}.jpg', 100 + k, 200)

    def found(name, image):
        boxes = [(0, (10, 10, 60, 30), None), (1, (0, 0, 150, 90), None)]
        if name.endswith('.pt'):
            return boxes
        # the export finds the same plate a little shifted, loses the vehicle in one photo, adds a box in another
        shifted = [(0, (11, 10, 61, 30), None)]
        if image.shape[0] == 100:
            return shifted
        if image.shape[0] == 101:
            return shifted + [boxes[1], (0, (100, 50, 120, 60), None)]
        return shifted + [(0, boxes[1][1], None)]                 # the vehicle's box, called a plate

    yolo.found = staticmethod(found)
    return tmp_path, out_dir


def run_export(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['export_models.py', *args])
    export_models.main()


def test_export_moves_the_model_and_compares_it(export_setup, yolo, monkeypatch, capsys):
    tmp_path, out_dir = export_setup
    yolo.export_to = str(tmp_path / 'plate_detector.onnx')
    run_export(monkeypatch, '--images', str(tmp_path / 'photos'))
    out = capsys.readouterr().out
    assert yolo.exports == [{'format': 'onnx', 'imgsz': 640, 'half': False, 'int8': False, 'device': 'cpu',
                             'data': None}]
    assert open(out_dir / 'plate_detector.onnx', 'rb').read() == b'onnx'
    assert not os.path.exists(tmp_path / 'plate_detector.onnx')            # moved, not copied
    assert 'Exported: exported/plate_detector.onnx' in out
    assert 'Same boxes (IoU > 0.9): 4/6; extra boxes from the export: 2' in out
    assert '3 photos: PyTorch' in out and 'PLATE_MODEL_PATH=exported/plate_detector.onnx' in out
    # each model is warmed up on one photo, then times all three
    assert [c[0] for c in yolo.calls].count(export_models.SOURCE) == 4
    exported_calls = [c[1] for c in yolo.calls if c[0] != export_models.SOURCE]
    assert len(exported_calls) == 4 and all(c['device'] is None for c in exported_calls)   # ONNX on CPU: its own runtime
    assert (str(out_dir / 'plate_detector.onnx'), 'detect') in yolo.made


def test_export_replaces_an_earlier_export_and_passes_int8_and_device(export_setup, yolo, monkeypatch, capsys):
    tmp_path, out_dir = export_setup
    os.makedirs(out_dir / 'plate_detector_openvino_model')
    (out_dir / 'plate_detector_openvino_model' / 'old.bin').write_text('old')
    yolo.export_to = str(tmp_path / 'plate_detector_openvino_model')
    run_export(monkeypatch, '--format', 'openvino', '--int8', '--device', '0', '--limit', '2',
               '--images', str(tmp_path / 'photos'))
    assert yolo.exports[0]['int8'] and yolo.exports[0]['data'] == 'plates/data.yaml'
    assert os.listdir(out_dir / 'plate_detector_openvino_model') == ['model.xml']   # the old one is gone
    assert '2 photos' in capsys.readouterr().out
    assert all(c[1]['device'] == '0' for c in yolo.calls)                # a GPU is passed on

    (tmp_path / 'plate_detector.onnx').write_bytes(b'new')                 # and a single-file export
    (out_dir / 'plate_detector.onnx').write_bytes(b'old')
    yolo.export_to = str(tmp_path / 'plate_detector.onnx')
    run_export(monkeypatch, '--images', str(tmp_path / 'photos'))
    assert open(out_dir / 'plate_detector.onnx', 'rb').read() == b'onnx'


def test_export_without_photos_skips_the_comparison(export_setup, yolo, monkeypatch, capsys):
    tmp_path, _ = export_setup
    yolo.export_to = str(tmp_path / 'plate_detector.onnx')
    run_export(monkeypatch, '--images', str(tmp_path / 'none'))
    assert 'skipping the comparison' in capsys.readouterr().out
    assert yolo.calls == []


def test_running_export_models_py_as_a_program(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['export_models.py', '--limit', 'all'])
    with pytest.raises(SystemExit):
        runpy.run_path(export_models.__file__, run_name='__main__')
