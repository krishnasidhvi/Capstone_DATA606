"""Train the YOLO licence-plate detector used by the web app.

    python train_plate_detector.py [--model yolo26s.pt] [--epochs 25]
                                   [--no-extra-data] [--device mps|cuda|cpu]

Data
  * Roboflow License Plates (245 train / 70 valid / 35 test photos; classes
    0 license-plate, 1 vehicle). Its valid split selects the best epoch and
    its test split is never trained on.
  * By default, extra training photos from the Hugging Face dataset
    keremberke/license-plate-object-detection. That dataset labels plates
    only, so vehicles are pseudo-labelled with a COCO-pretrained YOLO model
    (car, motorcycle, bus, truck). Its three large near-duplicate Vietnamese
    groups are capped at 700 photos each.

The best weights are copied to static/models/plate_detector.pt. Run
evaluate.py afterwards to measure them.
"""
import argparse
import glob
import io
import json
import os
import random
import re
import shutil
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_URL = 'https://public.roboflow.com/ds/Fvu9AlEvjv?key=TdHG7wYWk4'
DATA_DIR = os.path.join(ROOT, 'datasets', 'plates')
EXTRA_URL = 'https://huggingface.co/datasets/keremberke/license-plate-object-detection/resolve/main/data/{split}.zip'
EXTRA_DIR = os.path.join(ROOT, 'datasets', 'plates_extra')
MERGED_DIR = os.path.join(ROOT, 'datasets', 'plates_merged')
OUT_PATH = os.path.join(ROOT, 'static', 'models', 'plate_detector.pt')

GROUP_CAP = 700                 # max photos per near-duplicate group
PSEUDO_LABEL_MODEL = 'yolo11m.pt'
COCO_VEHICLES = [2, 3, 5, 7]    # car, motorcycle, bus, truck


def _download_zip(url, dest):
    print(f'Downloading {url} ...')
    with urllib.request.urlopen(url) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(dest)


def download_dataset():
    if not os.path.exists(os.path.join(DATA_DIR, 'data.yaml')):
        _download_zip(DATASET_URL, DATA_DIR)
    return DATA_DIR


def download_extra_dataset(splits=('train',)):
    for split in splits:
        dest = os.path.join(EXTRA_DIR, split)
        if not os.path.exists(os.path.join(dest, '_annotations.coco.json')):
            _download_zip(EXTRA_URL.format(split=split), dest)
    return EXTRA_DIR


def _group(file_name):
    """Source of an extra photo: 'openimages', or its name without the number."""
    stem = file_name.split('_jpg')[0]
    return 'openimages' if re.fullmatch(r'[0-9a-f]{16}', stem) else re.sub(r'\d+.*', '', stem)


def build_merged_dataset(device=None):
    """Roboflow train + capped extra train (vehicles pseudo-labelled)."""
    yaml_path = os.path.join(MERGED_DIR, 'data.yaml')
    if os.path.exists(yaml_path):
        return yaml_path
    from ultralytics import YOLO

    download_dataset()
    download_extra_dataset(['train'])
    for split in ('train', 'valid'):
        for kind in ('images', 'labels'):
            os.makedirs(os.path.join(MERGED_DIR, split, kind), exist_ok=True)
            for f in glob.glob(os.path.join(DATA_DIR, split, kind, '*')):
                shutil.copy(f, os.path.join(MERGED_DIR, split, kind))

    src = os.path.join(EXTRA_DIR, 'train')
    coco = json.load(open(os.path.join(src, '_annotations.coco.json')))
    plates = {}
    for ann in coco['annotations']:
        plates.setdefault(ann['image_id'], []).append(ann['bbox'])
    groups = {}
    for image in coco['images']:
        groups.setdefault(_group(image['file_name']), []).append(image)
    rng = random.Random(0)
    chosen = []
    for images in groups.values():
        rng.shuffle(images)
        chosen += images[:GROUP_CAP]

    labeller = YOLO(PSEUDO_LABEL_MODEL)
    for start in range(0, len(chosen), 64):
        batch = chosen[start:start + 64]
        results = labeller([os.path.join(src, im['file_name']) for im in batch],
                           classes=COCO_VEHICLES, conf=0.4, verbose=False, device=device)
        for image, result in zip(batch, results):
            w, h = image['width'], image['height']
            lines = [f'0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}'
                     for x, y, bw, bh in plates.get(image['id'], [])]
            lines += [f'1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}'
                      for cx, cy, bw, bh in result.boxes.xywhn.cpu().numpy()]
            shutil.copy(os.path.join(src, image['file_name']), os.path.join(MERGED_DIR, 'train', 'images'))
            label = os.path.splitext(image['file_name'])[0] + '.txt'
            open(os.path.join(MERGED_DIR, 'train', 'labels', label), 'w').write('\n'.join(lines))

    with open(yaml_path, 'w') as f:
        f.write(f"path: {MERGED_DIR}\ntrain: train/images\nval: valid/images\n"
                f"test: {os.path.join(DATA_DIR, 'test', 'images')}\n"
                "nc: 2\nnames: ['license-plate', 'vehicle']\n")
    print(f"Merged training set: {len(os.listdir(os.path.join(MERGED_DIR, 'train', 'images')))} photos")
    return yaml_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='yolo26s.pt', help='pretrained weights to start from')
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--no-extra-data', action='store_true', help='train on the Roboflow dataset only')
    parser.add_argument('--device', default=None, help='mps, cuda, cpu (default: auto)')
    args = parser.parse_args()

    from ultralytics import YOLO

    if args.no_extra_data:
        data = os.path.join(download_dataset(), 'data.yaml')
    else:
        data = build_merged_dataset(args.device)
    model = YOLO(args.model)
    model.train(data=data, epochs=args.epochs, imgsz=640, batch=16, device=args.device,
                project=os.path.join(ROOT, 'runs'), name='plates', exist_ok=True)
    best = os.path.join(model.trainer.save_dir, 'weights', 'best.pt')
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    shutil.copy(best, OUT_PATH)
    print(f'Saved {OUT_PATH}. Run evaluate.py to measure it.')


if __name__ == '__main__':
    main()
