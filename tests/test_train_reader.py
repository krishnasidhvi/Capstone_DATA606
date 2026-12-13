"""train_plate_reader.py: the Indian plate data (download, splits by plate number), the replay crops
from other countries, a short real training run of a tiny stand-in model, and the real fast-plate-ocr
model converted to PyTorch and its trained weights written back to ONNX (these last tests need
onnx, onnxslim and onnx2torch, and are skipped without them)."""
import json
import os
import runpy
import sys
import types

import cv2
import numpy as np
import pytest

import plate_synth
import train_plate_detector
import train_plate_reader as tpr
from plate_formats import INDIAN_PATTERN

torch = pytest.importorskip('torch')

ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'


def plate_png(text, h=40, w=160):
    a = np.full((h, w, 3), 235, np.uint8)
    cv2.putText(a, text, (4, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return a


# --- Indian plate data -----------------------------------------------------------------------------

def test_download_india_writes_crops_and_labels_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tpr, 'INDIA_DIR', str(tmp_path / 'india'))
    fetched = []
    monkeypatch.setattr(tpr.urllib.request, 'urlretrieve',
                        lambda url, path: fetched.append(url) or open(path, 'wb').write(b'parquet'))
    rows = [{'image': {'bytes': cv2.imencode('.png', plate_png(t))[1].tobytes()}, 'plate_text': t}
            for t in ('KA01AB1234', None, 'MH12CD5678')]
    read = []
    parquet = types.SimpleNamespace(read_table=lambda path, columns: read.append((path, columns)) or
                                    types.SimpleNamespace(to_pylist=lambda: rows))
    monkeypatch.setitem(sys.modules, 'pyarrow', types.SimpleNamespace(parquet=parquet))
    monkeypatch.setitem(sys.modules, 'pyarrow.parquet', parquet)

    got = tpr.download_india()
    assert fetched == [tpr.INDIA_URL] and 'Downloading' in capsys.readouterr().out
    assert read == [(str(tmp_path / 'india' / 'train.parquet'), ['image', 'plate_text'])]
    assert [(os.path.relpath(p, tmp_path), t) for p, t in got] == [
        ('india/crops/00000.png', 'KA01AB1234'), ('india/crops/00001.png', None), ('india/crops/00002.png', 'MH12CD5678')]
    assert cv2.imread(got[0][0]).shape == (40, 160, 3)
    assert tpr.download_india() == got and len(fetched) == 1          # read from labels.json the second time


def test_indian_splits_keep_each_plate_in_one_split(monkeypatch):
    rng = plate_synth.seeded(1)
    plates = sorted({plate_synth.random_plate(rng) for _ in range(400)})
    rows = [(f'{p}-{k}.png', p) for p in plates for k in range(1 + len(p) % 3)]   # some plates photographed twice
    rows += [('bad1.png', None), ('bad2.png', ''), ('bad3.png', 'HELLO'), ('bad4.png', 'KA01AB12345')]
    monkeypatch.setattr(tpr, 'download_india', lambda: rows)

    splits = tpr.indian_splits()
    seen = {name: {t for _, t in items} for name, items in splits.items()}
    assert not (seen['train'] & seen['valid'] or seen['train'] & seen['test'] or seen['valid'] & seen['test'])
    assert seen['train'] | seen['valid'] | seen['test'] == set(plates)          # the bad labels are left out
    n = len(plates)
    assert (len(seen['test']), len(seen['valid'])) == (int(.15 * n), int(.3 * n) - int(.15 * n))
    assert sum(len(v) for v in splits.values()) == len(rows) - 4
    assert all(INDIAN_PATTERN.match(t) for items in splits.values() for _, t in items)
    assert tpr.indian_splits() == splits                                         # the same every time


# --- replay crops -------------------------------------------------------------------------------------

def test_replay_crops_from_both_detector_datasets(tmp_path, monkeypatch):
    extra = tmp_path / 'extra' / 'train'
    os.makedirs(extra)
    cv2.imwrite(str(extra / 'e.jpg'), np.zeros((100, 200, 3), np.uint8))
    coco = {'images': [{'id': 7, 'file_name': 'e.jpg'}],
            'annotations': [{'image_id': 7, 'bbox': [10, 20, 40, 12]},          # kept
                            {'image_id': 7, 'bbox': [10, 20, 29, 12]},          # too narrow
                            {'image_id': 7, 'bbox': [10, 20, 40, 9]}]}          # too short
    (extra / '_annotations.coco.json').write_text(json.dumps(coco))
    data = tmp_path / 'plates' / 'train'
    os.makedirs(data / 'images')
    os.makedirs(data / 'labels')
    cv2.imwrite(str(data / 'images' / 'r.jpg'), np.zeros((100, 200, 3), np.uint8))
    (data / 'labels' / 'r.txt').write_text('0 0.5 0.5 0.2 0.1\n1 0.5 0.5 0.9 0.9\n0 0.1 0.1 0.1 0.1\n')
    monkeypatch.setattr(train_plate_detector, 'download_extra_dataset', lambda splits: str(tmp_path / 'extra'))
    monkeypatch.setattr(train_plate_detector, 'download_dataset', lambda: str(tmp_path / 'plates'))

    crops = tpr.replay_crops()
    assert crops == [(str(extra / 'e.jpg'), (10, 20, 50, 32)),
                     (str(data / 'images' / 'r.jpg'), (80, 45, 120, 55))]       # the vehicle and a 20 px plate dropped
    assert tpr.replay_crops(limit=0) == crops[1:]


def test_load_crop_pads_and_stays_inside_the_image(tmp_path):
    path = str(tmp_path / 'a.png')
    cv2.imwrite(path, np.arange(100 * 200 * 3, dtype=np.uint32).reshape(100, 200, 3).astype(np.uint8))
    assert tpr.load_crop(path).shape == (100, 200, 3)
    assert tpr.load_crop(path, (100, 50, 200, 70)).shape == (22, 105, 3)       # 5% each side, clipped on the right
    assert tpr.load_crop(path, (0, 0, 100, 40), pad=0).shape == (40, 100, 3)


def test_base_model_files_come_from_fast_plate_ocr(monkeypatch, tmp_path):
    hub = pytest.importorskip('fast_plate_ocr.inference.hub')
    asked = []
    monkeypatch.setattr(hub, 'download_model', lambda model_name: asked.append(model_name) or
                        (tmp_path / 'm.onnx', tmp_path / 'm.yaml'))
    assert tpr.base_model_files() == (str(tmp_path / 'm.onnx'), str(tmp_path / 'm.yaml'))
    assert asked == [tpr.BASE_MODEL]


# --- a short training run ---------------------------------------------------------------------------

class Tiny(torch.nn.Module):
    """Stands in for the converted plate reader: (batch, 64, 128, 3) uint8 -> plate and region probabilities."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.plate = torch.nn.Linear(3, tpr.SLOTS * len(ALPHABET))
        self.region = torch.nn.Linear(3, 4)

    def forward(self, x):
        f = x.float().mean(dim=(1, 2)) / 255
        return (self.plate(f).view(-1, tpr.SLOTS, len(ALPHABET)).softmax(-1), self.region(f).softmax(-1))


@pytest.fixture
def training(tmp_path, monkeypatch):
    (tmp_path / 'model.yaml').write_text(f'alphabet: "{ALPHABET}"\n')
    monkeypatch.setattr(tpr, 'ROOT', str(tmp_path))
    monkeypatch.setattr(tpr, 'base_model_files', lambda: (str(tmp_path / 'model.onnx'), str(tmp_path / 'model.yaml')))
    crops = {}
    for split, texts in {'train': ['KA01AB1234', 'MH12CD5678'], 'valid': ['DL3CAB1234', 'TN09ZZ0001']}.items():
        crops[split] = []
        for t in texts:
            path = str(tmp_path / f'{t}.png')
            cv2.imwrite(path, plate_png(t))
            crops[split].append((path, t))
    monkeypatch.setattr(tpr, 'indian_splits', lambda: {**crops, 'test': []})
    other = str(tmp_path / 'other.jpg')
    cv2.imwrite(other, np.full((100, 200, 3), 200, np.uint8))
    monkeypatch.setattr(tpr, 'replay_crops', lambda: [(other, (20, 20, 120, 60))] * 302)
    monkeypatch.setattr(plate_synth, 'fonts', lambda: ['no-font-needed.ttf'])
    monkeypatch.setattr(plate_synth, 'render', lambda text, rng, font_files: plate_png(text))
    made, exported = [], []
    monkeypatch.setattr(tpr, 'trainable_model', lambda onnx_path, batch, device: made.append((onnx_path, batch, device))
                        or Tiny().to(device))
    monkeypatch.setattr(tpr, 'export', lambda state, batch, out: exported.append((state, batch, out)))
    return tmp_path, made, exported


def test_training_runs_validates_and_exports_the_best_weights(training, monkeypatch, capsys):
    tmp_path, made, exported = training
    out = str(tmp_path / 'reader.onnx')
    monkeypatch.setattr(sys, 'argv', ['train_plate_reader.py', '--steps', '200', '--batch', '4', '--workers', '0',
                                      '--device', 'cpu', '--lr', '0.05', '--out', out])
    tpr.main()
    printed = capsys.readouterr().out
    assert 'step 100/200' in printed and 'step 200/200' in printed
    assert "valid: {'clean':" in printed and 'other_countries_unchanged' in printed
    assert made == [(str(tmp_path / 'model.onnx'), 4, 'cpu')] * 2              # student and teacher

    best = json.load(open(tmp_path / 'runs' / 'plate_reader' / 'best.json'))
    assert best['step'] == 200 and set(best) == {'step', 'clean', 'blurry', 'other_countries_unchanged'}
    assert all(0 <= best[k] <= 1 for k in ('clean', 'blurry', 'other_countries_unchanged'))
    [(state, batch, path)] = exported
    assert (batch, path) == (4, out)
    assert set(state) == set(Tiny().state_dict())
    # The tiny model only sees average colours, but it learns how Indian plates start: a state's two
    # letters, then two district digits (the untrained one reads 'OA3A9EHO4N').
    from plate_formats import greedy

    def reads(model):
        x = torch.from_numpy(cv2.resize(plate_png('KA01AB1234'), (128, 64))[None])
        return greedy(model(x)[0][0].detach().numpy(), ALPHABET, '_')[0]

    trained = Tiny()
    trained.load_state_dict(state)
    text = reads(trained)
    assert not INDIAN_PATTERN.match(reads(Tiny()))
    assert text[:2].isalpha() and text[2:4].isdigit() and len(text) >= 8, text


def test_training_keeps_only_a_better_checkpoint(training, monkeypatch):
    tmp_path, _, exported = training
    saved = []
    real_save = torch.save
    monkeypatch.setattr(torch, 'save', lambda obj, path: saved.append(path) or real_save(obj, path))
    monkeypatch.setattr(sys, 'argv', ['train_plate_reader.py', '--steps', '1000', '--batch', '2', '--workers', '0',
                                      '--device', 'cpu', '--lr', '0'])          # no learning: the score never improves
    tpr.main()
    assert json.load(open(tmp_path / 'runs' / 'plate_reader' / 'best.json'))['step'] == 500
    assert len(saved) == 1 and len(exported) == 1


def test_training_that_runs_out_of_data_exports_the_best_so_far(training, monkeypatch):
    # The data stream never ends in practice; if a loader did, the best checkpoint is still exported.
    import itertools

    tmp_path, _, exported = training
    real = torch.utils.data.DataLoader
    monkeypatch.setattr(torch.utils.data, 'DataLoader', lambda *a, **k: itertools.islice(real(*a, **k), 600))
    monkeypatch.setattr(sys, 'argv', ['train_plate_reader.py', '--steps', '1000', '--batch', '2', '--workers', '0',
                                      '--device', 'cpu'])
    tpr.main()
    assert json.load(open(tmp_path / 'runs' / 'plate_reader' / 'best.json'))['step'] == 500
    assert len(exported) == 1


def test_running_train_plate_reader_py_as_a_program(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['train_plate_reader.py', '--steps', 'lots'])
    with pytest.raises(SystemExit):
        runpy.run_path(tpr.__file__, run_name='__main__')


# --- the real model: convert to PyTorch, and write trained weights back into ONNX ----------------------

def test_trained_weights_are_written_back_into_the_onnx_model(tmp_path):
    for module in ('onnx', 'onnxslim', 'onnx2torch', 'onnxruntime'):
        pytest.importorskip(module)
    import onnxruntime as ort
    import yaml

    onnx_path, config_path = tpr.base_model_files()          # fast-plate-ocr's model (downloaded once)
    model = tpr.trainable_model(onnx_path, 2, 'cpu')
    x = np.random.default_rng(1).integers(0, 255, (2, 64, 128, 3), dtype=np.uint8)
    with torch.no_grad():
        plate, region = model(torch.from_numpy(x))
    original = ort.InferenceSession(onnx_path).run(['plate'], {'input': x})[0]
    assert np.abs(plate.numpy() - original).max() < 1e-4      # the converted model gives the same answers
    with torch.no_grad():
        again = model(torch.from_numpy(x[::-1].copy()))[0]   # reshapes reuse their cached shapes
    assert np.abs(again.numpy() - original[::-1]).max() < 1e-4

    # training changes the parameters only; the graph's constants (buffers) stay as they are
    torch.manual_seed(0)
    learned = {name for name, _ in model.named_parameters()}
    trained = {k: v + 0.01 * torch.randn_like(v) if k in learned else v for k, v in model.state_dict().items()}
    out = str(tmp_path / 'reader' / 'plate_reader_india.onnx')
    tpr.export(trained, 2, out)                               # raises if the ONNX file disagrees with PyTorch
    assert yaml.safe_load(open(out[:-5] + '.yaml')) == yaml.safe_load(open(config_path))
    session = ort.InferenceSession(out)
    three = np.concatenate([x, x[:1]])
    got = session.run(['plate'], {'input': three})[0]         # any batch size, like the original
    assert got.shape == (3,) + original.shape[1:]
    import onnx
    from onnx import numpy_helper

    def weights(path):
        return {i.name: numpy_helper.to_array(i) for i in onnx.load(path).graph.initializer}

    before, after = weights(onnx_path), weights(out)
    assert set(before) == set(after)                          # the same graph
    changed = [name for name in before if not np.array_equal(before[name], after[name])]
    assert len(changed) == len(learned)                       # every trained weight is in it, nothing else changed


def test_export_refuses_weights_it_cannot_place(tmp_path, monkeypatch):
    for module in ('onnx', 'onnxslim', 'onnx2torch', 'onnxruntime'):
        pytest.importorskip(module)
    onnx_path, _ = tpr.base_model_files()
    real = tpr.trainable_model

    def with_extra_layer(path, batch, device):
        model = real(path, batch, device)
        model.add_module('extra', torch.nn.Linear(3, 3))      # a weight the ONNX file does not have
        return model

    monkeypatch.setattr(tpr, 'trainable_model', with_extra_layer)
    state = with_extra_layer(onnx_path, 2, 'cpu').state_dict()
    with pytest.raises(RuntimeError, match='No ONNX weight matches extra'):
        tpr.export(state, 2, str(tmp_path / 'r.onnx'))


def test_export_fails_loudly_if_the_onnx_file_disagrees(tmp_path, monkeypatch):
    for module in ('onnx', 'onnxslim', 'onnx2torch', 'onnxruntime'):
        pytest.importorskip(module)
    import onnxruntime

    class Wrong:                                              # as if the weights went to the wrong places
        def __init__(self, path):
            self.real = real(path)

        def run(self, names, feeds):
            return [out + 0.01 for out in self.real.run(names, feeds)]

    real = onnxruntime.InferenceSession
    monkeypatch.setattr(onnxruntime, 'InferenceSession', Wrong)
    onnx_path, _ = tpr.base_model_files()
    state = tpr.trainable_model(onnx_path, 2, 'cpu').state_dict()
    with pytest.raises(RuntimeError, match='does not match the trained one'):
        tpr.export(state, 2, str(tmp_path / 'r.onnx'))
