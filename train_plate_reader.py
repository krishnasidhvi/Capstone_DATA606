"""Fine-tune the plate reader for Indian and small, blurry plates.

    pip install onnx onnx2torch onnxslim pyarrow     # plus torch, from ultralytics
    python train_plate_reader.py [--steps 3000] [--device mps|cuda|cpu]

Starts from fast-plate-ocr's cct-s-v2-global-model and trains on:
  * synthetic Indian plates (plate_synth.py), 40% of each batch;
  * real Indian plate crops (Hugging Face zenitsu09/indian-number-plate,
    split by plate number: 70% train, 15% valid, 15% test), 35%;
  * other countries' plates from the detector's training data, 25%. These have
    no text labels: the model is trained to keep giving the original model's
    answers on them (distillation), so it does not forget non-Indian plates.
Most images are degraded on the fly (shrunk, blurred, compressed, upscaled,
re-lit) like photos taken from far away with digital zoom.

The weights are written back into a copy of the original ONNX file, so the
app loads the result like any fast-plate-ocr model:
static/models/plate_reader_india.onnx and .yaml.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
import urllib.request

import cv2
import numpy as np

from plate_formats import INDIAN_PATTERN

ROOT = os.path.dirname(os.path.abspath(__file__))
INDIA_URL = 'https://huggingface.co/datasets/zenitsu09/indian-number-plate/resolve/main/data/train-00000-of-00001.parquet'
INDIA_DIR = os.path.join(ROOT, 'datasets', 'plates_india')
BASE_MODEL = 'cct-s-v2-global-model'
OUT_PATH = os.path.join(ROOT, 'static', 'models', 'plate_reader_india.onnx')
SLOTS, PAD = 10, '_'


# --- data -----------------------------------------------------------------------

def download_india():
    """Download the Indian plate crops once; returns [(crop path, plate text or None)]."""
    labels = os.path.join(INDIA_DIR, 'labels.json')
    if not os.path.exists(labels):
        import pyarrow.parquet as pq

        os.makedirs(os.path.join(INDIA_DIR, 'crops'), exist_ok=True)
        parquet = os.path.join(INDIA_DIR, 'train.parquet')
        print(f'Downloading {INDIA_URL} ...')
        urllib.request.urlretrieve(INDIA_URL, parquet)
        table = pq.read_table(parquet, columns=['image', 'plate_text']).to_pylist()
        rows = []
        for i, row in enumerate(table):
            path = os.path.join(INDIA_DIR, 'crops', f'{i:05d}.png')
            cv2.imwrite(path, cv2.imdecode(np.frombuffer(row['image']['bytes'], np.uint8), cv2.IMREAD_COLOR))
            rows.append([os.path.relpath(path, INDIA_DIR), row['plate_text']])
        json.dump(rows, open(labels, 'w'))
    return [(os.path.join(INDIA_DIR, p), t) for p, t in json.load(open(labels))]


def indian_splits():
    """Train/valid/test split by plate number, so no plate is in two splits."""
    rows = download_india()

    def ok(t):
        return bool(t and INDIAN_PATTERN.match(t) and len(t) <= SLOTS)

    plates = sorted({t for _, t in rows if ok(t)})
    random.Random(42).shuffle(plates)
    n = len(plates)
    test, valid = set(plates[:int(.15 * n)]), set(plates[int(.15 * n):int(.3 * n)])
    splits = {'train': [], 'valid': [], 'test': []}
    for path, t in rows:
        if ok(t):
            splits['test' if t in test else 'valid' if t in valid else 'train'].append((path, t))
    return splits


def replay_crops(limit=4000):
    """Plate boxes from the detector's training photos (other countries)."""
    from train_plate_detector import download_dataset, download_extra_dataset

    extra = os.path.join(download_extra_dataset(['train']), 'train')
    coco = json.load(open(os.path.join(extra, '_annotations.coco.json')))
    images = {i['id']: i for i in coco['images']}
    anns = coco['annotations'][:]
    random.Random(0).shuffle(anns)
    crops = []
    for a in anns[:limit]:
        x, y, w, h = map(int, a['bbox'])
        if w >= 30 and h >= 10:
            crops.append((os.path.join(extra, images[a['image_id']]['file_name']), (x, y, x + w, y + h)))
    data_dir = download_dataset()
    import glob
    for f in glob.glob(os.path.join(data_dir, 'train', 'images', '*.jpg')):
        label = f.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep).rsplit('.', 1)[0] + '.txt'
        H, W = cv2.imread(f).shape[:2]
        for line in open(label).read().splitlines():
            if line.startswith('0 '):
                _, cx, cy, bw, bh = map(float, line.split())
                box = (int((cx - bw / 2) * W), int((cy - bh / 2) * H), int((cx + bw / 2) * W), int((cy + bh / 2) * H))
                if box[2] - box[0] >= 30:
                    crops.append((f, box))
    return crops


def load_crop(path, box=None, pad=0.05):
    image = cv2.imread(path)
    if box is None:
        return image
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return image[max(0, y1 - py):y2 + py, max(0, x1 - px):x2 + px]


# --- model ------------------------------------------------------------------------

def base_model_files():
    from fast_plate_ocr.inference import hub

    onnx_path, config_path = hub.download_model(model_name=BASE_MODEL)
    return str(onnx_path), str(config_path)


def trainable_model(onnx_path, batch, device):
    """The ONNX model as a PyTorch module with a fixed batch size. Shapes are
    folded into constants (and cached), which keeps the GPU from stalling."""
    import onnx
    import onnxslim
    import torch
    from onnx2torch import convert
    from onnx2torch.node_converters import reshape

    def cached_reshape(self, x, shape):
        if getattr(self, '_shape', None) is None:
            self._shape = [int(v) for v in shape.tolist()]
        return torch.reshape(x, [x.shape[i] if d == 0 else d for i, d in enumerate(self._shape)])

    reshape.OnnxReshape.forward = cached_reshape
    model = onnx.load(onnx_path)
    for value in list(model.graph.input) + list(model.graph.output):
        value.type.tensor_type.shape.dim[0].dim_value = batch
    return convert(onnxslim.slim(model)).to(device)


def export(state_dict, batch, out_path):
    """Write trained weights into a copy of the original ONNX model (same graph,
    dynamic batch size), then check it against the PyTorch model."""
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import numpy_helper

    onnx_path, config_path = base_model_files()
    start = trainable_model(onnx_path, batch, 'cpu')
    original = onnx.load(onnx_path)
    by_size = {}
    for init in original.graph.initializer:
        by_size.setdefault(numpy_helper.to_array(init).size, []).append(init)
    replaced = 0
    for name, param in start.named_parameters():
        before = param.detach().numpy()
        for init in by_size.get(before.size, []):
            value = numpy_helper.to_array(init)
            if value.shape == before.shape and np.array_equal(value, before):
                new = state_dict[name].cpu().numpy()
            elif value.ndim == 2 and value.T.shape == before.shape and np.array_equal(value.T, before):
                new = state_dict[name].cpu().numpy().T
            else:
                continue
            init.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(new.astype(value.dtype)), init.name))
            replaced += 1
            break
        else:
            raise RuntimeError(f'No ONNX weight matches {name}')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(original, out_path)
    shutil.copy(config_path, out_path[:-5] + '.yaml')

    trained = trainable_model(onnx_path, batch, 'cpu')
    trained.load_state_dict(state_dict)
    x = np.random.default_rng(0).integers(0, 255, (batch, 64, 128, 3), dtype=np.uint8)
    with torch.no_grad():
        expected = trained(torch.from_numpy(x))[0].numpy()
    got = ort.InferenceSession(out_path).run(['plate'], {'input': x})[0]
    diff = float(np.abs(expected - got).max())
    print(f'Exported {out_path} ({replaced} weights replaced, max difference {diff:.1e})')
    if diff > 1e-4:
        raise RuntimeError('Exported model does not match the trained one')


# --- training ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--device', default=None, help='mps, cuda or cpu (default: best available)')
    parser.add_argument('--out', default=OUT_PATH, help='where to write the .onnx model (and its .yaml)')
    args = parser.parse_args()

    import torch
    import plate_synth
    from plate_formats import decode, greedy

    device = args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    onnx_path, config_path = base_model_files()
    import yaml
    alphabet = yaml.safe_load(open(config_path))['alphabet']
    splits = indian_splits()
    replay = replay_crops()
    random.Random(1).shuffle(replay)
    replay_valid, replay = replay[:300], replay[300:]
    font_files = plate_synth.fonts()

    def prep(bgr):
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (128, 64), interpolation=cv2.INTER_LINEAR)

    def target(text):
        return [alphabet.index(c) for c in text.ljust(SLOTS, PAD)]

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = random.Random((info.id if info else 0) * 7919 + int(time.time() * 1000) % 100000)
            cv2.setNumThreads(1)
            while True:
                u = rng.random()
                if u < 0.4:
                    text = plate_synth.random_plate(rng)
                    a = plate_synth.jitter(plate_synth.render(text, rng, font_files), rng)
                    a = plate_synth.degrade(a, rng) if rng.random() < 0.75 else a
                elif u < 0.75:
                    path, text = rng.choice(splits['train'])
                    a = plate_synth.jitter(cv2.imread(path), rng)
                    a = plate_synth.degrade(a, rng, 1.0 if rng.random() < 0.6 else 0.35)
                else:
                    path, box = rng.choice(replay)
                    a = load_crop(path, box, rng.uniform(0, 0.1))
                    if rng.random() < 0.5:
                        a = plate_synth.degrade(a, rng, 0.35)
                    text = None
                labelled = text is not None
                yield torch.from_numpy(prep(a)), torch.tensor(target(text) if labelled else [0] * SLOTS), labelled

    # Start the data workers before the GPU is initialised (fork safety on macOS).
    loader = torch.utils.data.DataLoader(Stream(), batch_size=args.batch, drop_last=True, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
                                         multiprocessing_context='fork' if args.workers and os.name != 'nt' else None)
    batches = iter(loader)
    student = trainable_model(onnx_path, args.batch, device)
    teacher = trainable_model(onnx_path, args.batch, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=device in ('cuda', 'mps'))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))

    valid_rng = random.Random(2)
    valid = {'clean': [(prep(cv2.imread(p)), t) for p, t in splits['valid']],
             'blurry': [(prep(plate_synth.degrade(cv2.imread(p), valid_rng, 1.0)), t) for p, t in splits['valid']]}
    replay_images = [prep(load_crop(p, b)) for p, b in replay_valid]

    @torch.no_grad()
    def predict(model, images):
        model.eval()
        out = []
        for k in range(0, len(images), args.batch):
            chunk = images[k:k + args.batch]
            n = len(chunk)
            chunk = chunk + [chunk[0]] * (args.batch - n)
            out.append(model(torch.from_numpy(np.stack(chunk)).to(device))[0].float().cpu().numpy()[:n])
        model.train()
        return np.concatenate(out)

    teacher_replay = [greedy(p, alphabet, PAD)[0] for p in predict(teacher, replay_images)]

    def evaluate():
        result = {}
        for name, items in valid.items():
            probs = predict(student, [a for a, _ in items])
            result[name] = float(np.mean([decode(p, alphabet, PAD, 'india')[0] == t for p, (_, t) in zip(probs, items)]))
        result['other_countries_unchanged'] = float(np.mean(
            [greedy(p, alphabet, PAD)[0] == t for p, t in zip(predict(student, replay_images), teacher_replay)]))
        return result

    out_dir = os.path.join(ROOT, 'runs', 'plate_reader')
    os.makedirs(out_dir, exist_ok=True)
    best, step, t0 = -1.0, 0, time.time()
    student.train()
    for x, y, labelled in batches:
        x, y, labelled = x.to(device), y.to(device), labelled.to(device)
        plate, region = student(x)
        with torch.no_grad():
            t_plate, t_region = teacher(x)
        log_plate = torch.log(plate.clamp_min(1e-7))
        log_region = torch.log(region.clamp_min(1e-7))
        nll = -log_plate.gather(-1, y.unsqueeze(-1)).squeeze(-1).mean(-1)
        smooth = -log_plate.mean(-1).mean(-1)
        loss_text = (0.95 * nll + 0.05 * smooth)[labelled].mean() if labelled.any() else 0 * nll.sum()
        kd = (t_plate * (torch.log(t_plate.clamp_min(1e-7)) - log_plate)).sum(-1).mean(-1)
        loss_keep = kd[~labelled].mean() if (~labelled).any() else 0 * kd.sum()
        loss_region = (t_region * (torch.log(t_region.clamp_min(1e-7)) - log_region)).sum(-1).mean()
        loss = loss_text + loss_keep + 0.2 * loss_region
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 100 == 0:
            print(f'step {step}/{args.steps}  loss {loss.item():.3f}  {time.time() - t0:.0f}s', flush=True)
        if step % 500 == 0 or step == args.steps:
            r = evaluate()
            score = r['clean'] + r['blurry'] + 0.5 * r['other_countries_unchanged']
            print(f'  valid: {r}', flush=True)
            if score > best:
                best = score
                torch.save(student.state_dict(), os.path.join(out_dir, 'best.pt'))
                json.dump({'step': step, **r}, open(os.path.join(out_dir, 'best.json'), 'w'))
        if step >= args.steps:
            break
    export(torch.load(os.path.join(out_dir, 'best.pt'), map_location='cpu'), args.batch, args.out)
    print('Run evaluate.py --india to measure it.')


if __name__ == '__main__':
    main()
