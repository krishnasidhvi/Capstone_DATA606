"""Measure the plate pipeline on the Roboflow License Plates dataset.

    python evaluate.py [--split test|valid|all] [--ocr-engine easyocr|tesseract]

Reports
  * detection precision/recall of licence plates (IoU >= 0.5): YOLO's
    defaults, plus the on-vehicle filter, plus the app's confidence cut-off;
  * OCR accuracy on the hand-labelled plates in benchmark/plate_text.json,
    read from the labelled boxes (so OCR is measured on its own);
  * end-to-end accuracy: labelled plates that were both detected and read
    correctly;
  * how OCR accuracy depends on OCR confidence, to pick OCR_MIN_CONFIDENCE.

Note: the shipped weights were selected on the valid split, so `test` is the
unbiased detection figure. OCR is not trained on either split.
"""
import argparse
import glob
import json
import os

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def levenshtein(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def char_errors(text, accepted):
    """(errors, length) against the closest accepted reading."""
    return min((levenshtein(text, t), len(t)) for t in accepted)


def gt_plate_boxes(image_path, shape):
    h, w = shape[:2]
    label = image_path.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep).rsplit('.', 1)[0] + '.txt'
    boxes = []
    for line in open(label).read().splitlines():
        if not line.strip():
            continue
        cls, x, y, bw, bh = map(float, line.split())
        if int(cls) == 0:
            boxes.append((int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)))
    return boxes


def match(preds, gts, thr=0.5):
    """Greedy one-to-one matching by confidence. Returns {pred index: gt index}."""
    pairs, used = {}, set()
    for i in sorted(range(len(preds)), key=lambda i: -preds[i]['confidence']):
        best, best_iou = None, thr
        for j, g in enumerate(gts):
            if j not in used and iou(preds[i]['box'], g) >= best_iou:
                best, best_iou = j, iou(preds[i]['box'], g)
        if best is not None:
            pairs[i] = best
            used.add(best)
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=os.path.join(ROOT, 'datasets', 'plates'))
    parser.add_argument('--split', default='test', choices=['test', 'valid', 'all'])
    parser.add_argument('--ocr-engine', default=None, choices=['easyocr', 'tesseract'])
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.data_dir, 'data.yaml')):
        from train_plate_detector import download_dataset
        download_dataset()

    import app as pipeline
    if args.ocr_engine:
        pipeline.app.config['OCR_ENGINE'] = args.ocr_engine

    splits = ['test', 'valid'] if args.split == 'all' else [args.split]
    labels = json.load(open(os.path.join(ROOT, 'benchmark', 'plate_text.json')))['plates']
    labels = {(p['split'], p['image'], tuple(p['box'])): p['text'] for p in labels if p['text']}

    conf = pipeline.app.config['DETECTION_CONFIDENCE']
    # (label, require_vehicle, min_confidence) -> [tp, fp, fn]
    variants = [
        ('YOLO default (conf 0.25)', False, 0.25),
        ('+ on-vehicle filter', True, 0.25),
        (f'+ on-vehicle, conf {conf:.2f} (app)', True, conf),
    ]
    det = {v: [0, 0, 0] for v in variants}
    ocr_rows, e2e_ok, e2e_n = [], 0, 0
    for split in splits:
        for path in sorted(glob.glob(os.path.join(args.data_dir, split, 'images', '*.jpg'))):
            image = cv2.imread(path)
            gts = gt_plate_boxes(path, image.shape)
            name = os.path.basename(path)

            for v in variants:
                preds = pipeline.detect_plates(image, require_vehicle=v[1], min_confidence=v[2])
                pairs = match(preds, gts)
                det[v][0] += len(pairs)
                det[v][1] += len(preds) - len(pairs)
                det[v][2] += len(gts) - len(pairs)

            # End to end with the app's settings.
            preds = pipeline.detect_plates(image)
            pairs = {g: p for p, g in match(preds, gts).items()}
            for j, g in enumerate(gts):
                accepted = labels.get((split, name, g))
                if not accepted:
                    continue
                # OCR alone, on the labelled box.
                text, conf = pipeline.read_plate(image[g[1]:g[3], g[0]:g[2]])
                errors, length = char_errors(text, accepted)
                ocr_rows.append((text in accepted, errors, length, conf))
                # Full pipeline.
                e2e_n += 1
                if j in pairs:
                    e2e_text, _ = pipeline.read_plate(preds[pairs[j]]['crop'])
                    e2e_ok += e2e_text in accepted

    print(f"Split: {args.split}   OCR engine: {pipeline.app.config['OCR_ENGINE']}\n")
    print('Plate detection (IoU >= 0.5)')
    for v in variants:
        label, (tp, fp, fn) = v[0], det[v]
        print(f'  {label:<32} precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}'
              f'  (TP {tp}, FP {fp}, FN {fn})')

    n = len(ocr_rows)
    exact = sum(r[0] for r in ocr_rows)
    errs, chars = sum(r[1] for r in ocr_rows), sum(r[2] for r in ocr_rows)
    print(f'\nOCR on {n} labelled plates')
    print(f'  exact plate accuracy  {exact / n:.3f}  ({exact}/{n})')
    print(f'  character accuracy    {1 - errs / chars:.3f}')
    print(f'\nEnd to end (detected and read correctly)  {e2e_ok / max(e2e_n, 1):.3f}  ({e2e_ok}/{e2e_n})')

    print('\nOCR confidence threshold: readings kept vs. their accuracy')
    for thr in (0.0, 0.3, 0.5, 0.7, 0.9):
        kept = [r for r in ocr_rows if r[3] >= thr]
        if kept:
            print(f'  >= {thr:.1f}: {len(kept):3d}/{n} kept, {sum(r[0] for r in kept) / len(kept):.3f} exact')


if __name__ == '__main__':
    main()
