"""Train the YOLOv8 licence-plate detector used by the web app.

Downloads the Roboflow License Plates dataset (classes: 0 license-plate,
1 vehicle), fine-tunes yolov8n.pt, and copies the best weights to
static/models/plate_detector.pt.

    python train_plate_detector.py [--epochs 30] [--device mps|cuda|cpu]
"""
import argparse
import io
import os
import shutil
import urllib.request
import zipfile

from ultralytics import YOLO

DATASET_URL = 'https://public.roboflow.com/ds/Fvu9AlEvjv?key=TdHG7wYWk4'
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'datasets', 'plates')
OUT_PATH = os.path.join(ROOT, 'static', 'models', 'plate_detector.pt')


def download_dataset():
    if os.path.exists(os.path.join(DATA_DIR, 'data.yaml')):
        return
    print('Downloading dataset...')
    with urllib.request.urlopen(DATASET_URL) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(DATA_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', default=None, help='mps, cuda, cpu (default: auto)')
    args = parser.parse_args()

    download_dataset()
    model = YOLO(os.path.join(ROOT, 'yolov8n.pt'))
    model.train(
        data=os.path.join(DATA_DIR, 'data.yaml'),
        epochs=args.epochs,
        imgsz=640,
        batch=16,
        device=args.device,
        project=os.path.join(ROOT, 'runs'),
        name='plates',
        exist_ok=True,
    )
    best = os.path.join(model.trainer.save_dir, 'weights', 'best.pt')
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    shutil.copy(best, OUT_PATH)
    print(f'Saved {OUT_PATH}')
    YOLO(OUT_PATH).val(data=os.path.join(DATA_DIR, 'data.yaml'), split='test')


if __name__ == '__main__':
    main()
