"""Export the plate detector for faster or smaller deployments, and check it.

    python export_models.py                    # ONNX (CPU, any OS)
    python export_models.py --format openvino  # Intel CPUs and iGPUs (pip install openvino)
    python export_models.py --format engine    # NVIDIA TensorRT, run on the target GPU/Jetson
    python export_models.py --format onnx --half --device 0   # FP16 for a GPU

The exported model is written to static/models/exported/ and then compared
with the PyTorch detector on the test photos: speed per photo, and whether it
finds the same plates. Use it by setting PLATE_MODEL_PATH to the printed path.
(The plate readers are already ONNX models and need no export.)
"""
import argparse
import glob
import os
import shutil
import time

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ROOT, 'static', 'models', 'plate_detector.pt')
OUT_DIR = os.path.join(ROOT, 'static', 'models', 'exported')


def calibration_data():
    """The plate dataset's data.yaml, for INT8 calibration (downloaded if needed)."""
    from train_plate_detector import download_dataset
    return os.path.join(download_dataset(), 'data.yaml')


def boxes(model, image, device):
    result = model(image, conf=0.25, verbose=False, device=device)[0]
    return [(int(c), tuple(b)) for c, b in zip(result.boxes.cls.cpu().numpy(), result.boxes.xyxy.cpu().numpy())]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def timed(model, images, device):
    boxes(model, images[0], device)   # warm-up
    start = time.perf_counter()
    found = [boxes(model, im, device) for im in images]
    return found, (time.perf_counter() - start) / len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--format', default='onnx', help='onnx, openvino, engine (TensorRT), coreml, tflite, ...')
    parser.add_argument('--half', action='store_true', help='FP16 weights (GPU formats)')
    parser.add_argument('--int8', action='store_true', help='INT8 quantisation (openvino, engine, tflite)')
    parser.add_argument('--device', default='cpu', help="'cpu', '0' for the first GPU, 'mps' on Apple")
    parser.add_argument('--images', default=os.path.join(ROOT, 'datasets', 'plates', 'test', 'images'))
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()

    from ultralytics import YOLO

    exported = YOLO(SOURCE).export(format=args.format, imgsz=640, half=args.half, int8=args.int8,
                                   device=args.device, data=calibration_data() if args.int8 else None)
    os.makedirs(OUT_DIR, exist_ok=True)
    target = os.path.join(OUT_DIR, os.path.basename(str(exported).rstrip('/')))
    if os.path.exists(target):
        shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
    shutil.move(str(exported), target)
    print(f'\nExported: {os.path.relpath(target, ROOT)}')

    paths = sorted(glob.glob(os.path.join(args.images, '*.jpg')))[:args.limit]
    if not paths:
        print(f'No test photos in {args.images}; skipping the comparison.')
        return
    images = [cv2.imread(p) for p in paths]
    device = None if args.format in ('onnx', 'openvino', 'engine', 'tflite', 'coreml') and args.device == 'cpu' \
        else args.device
    reference, t_pt = timed(YOLO(SOURCE), images, args.device)
    candidate, t_ex = timed(YOLO(target, task='detect'), images, device)

    total = sum(len(r) for r in reference)
    matched = sum(1 for ref, cand in zip(reference, candidate) for c, b in ref
                  if any(c == c2 and iou(b, b2) > 0.9 for c2, b2 in cand))
    extra = sum(len(c) for c in candidate) - matched
    print(f'{len(images)} photos: PyTorch {t_pt * 1000:.0f} ms/photo, {args.format} {t_ex * 1000:.0f} ms/photo '
          f'({t_pt / t_ex:.1f}x)')
    print(f'Same boxes (IoU > 0.9): {matched}/{total}; extra boxes from the export: {extra}')
    print(f'\nTo use it:  PLATE_MODEL_PATH={os.path.relpath(target, ROOT)} gunicorn app:app')


if __name__ == '__main__':
    main()
