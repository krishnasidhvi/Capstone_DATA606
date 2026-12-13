"""Measure the plate pipeline on the Roboflow License Plates dataset.

    python evaluate.py [--split test|valid|all] [--ocr-engine ...] [--independent]

Reports
  * detection precision/recall of licence plates (IoU >= 0.5): YOLO's
    defaults, the app's confidence cut-off, and the optional on-vehicle filter;
  * OCR accuracy on the hand-labelled plates in benchmark/plate_text.json,
    read from the labelled boxes (so OCR is measured on its own);
  * end-to-end accuracy: labelled plates that were both detected and read
    correctly;
  * how well the "uncertain" flag separates wrong readings from right ones.

With --independent it also uses the test split of a different dataset
(downloaded to datasets/plates_extra/ on first use): OCR on the 50
hand-labelled plates of benchmark/plate_text_independent.json, and plate
detection on all 882 photos. With --india it reads the held-out Indian test
plates (datasets/plates_india/), as photographed and artificially blurred.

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


def independent_ocr(pipeline):
    from train_plate_detector import download_extra_dataset
    data_dir = download_extra_dataset(['test'])
    plates = json.load(open(os.path.join(ROOT, 'benchmark', 'plate_text_independent.json')))['plates']
    exact = errs = chars = flagged = caught = 0
    for p in plates:
        image = cv2.imread(os.path.join(data_dir, 'test', p['image']))
        reading = pipeline.read_plate(pipeline.plate_crop(image, p['box']))
        e, n = char_errors(reading['text'], p['text'])
        ok = reading['text'] in p['text']
        exact, errs, chars = exact + ok, errs + e, chars + n
        flagged += pipeline.is_uncertain(reading)
        caught += pipeline.is_uncertain(reading) and not ok
    n = len(plates)
    print(f'\nIndependent OCR check on {n} plates from another dataset')
    print(f'  exact plate accuracy  {exact / n:.3f}  ({exact}/{n})')
    print(f'  character accuracy    {1 - errs / chars:.3f}')
    print(f'  flagged uncertain {flagged}/{n}, catching {caught} of {n - exact} wrong readings')


def independent_detection(pipeline):
    """Plate detection on the extra dataset's test split (882 photos), which no
    shipped model is trained on. It labels plates only."""
    from train_plate_detector import download_extra_dataset
    test_dir = os.path.join(download_extra_dataset(['test']), 'test')
    coco = json.load(open(os.path.join(test_dir, '_annotations.coco.json')))
    gts = {}
    for ann in coco['annotations']:
        x, y, w, h = ann['bbox']
        gts.setdefault(ann['image_id'], []).append((x, y, x + w, y + h))
    tp = fp = fn = 0
    for item in coco['images']:
        preds = pipeline.detect_plates(cv2.imread(os.path.join(test_dir, item['file_name'])))
        boxes = gts.get(item['id'], [])
        pairs = match(preds, boxes)
        tp, fp, fn = tp + len(pairs), fp + len(preds) - len(pairs), fn + len(boxes) - len(pairs)
    print(f"\nIndependent detection check on {len(coco['images'])} photos from another dataset (app settings)")
    print(f'  precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}  (TP {tp}, FP {fp}, FN {fn})')


def india_ocr(pipeline):
    """OCR on the held-out Indian test plates (split by plate number, never
    trained on): as photographed, and shrunk and blurred to two fixed levels."""
    from plate_synth import blur_like_zoom
    from train_plate_reader import indian_splits

    plates = indian_splits()['test']
    levels = [('as photographed', None), ('20 px tall, blurred', 20), ('14 px tall, blurred', 14)]
    print(f'\nIndian plates: {len(plates)} test crops of {len({t for _, t in plates})} plates (exact plate accuracy)')
    for name, height in levels:
        ok = flagged = caught = 0
        for path, text in plates:
            crop = cv2.imread(path)
            if height:
                crop = blur_like_zoom(crop, height)
            reading = pipeline.read_plate(crop)
            right = reading['text'] == text
            ok += right
            flagged += pipeline.is_uncertain(reading)
            caught += pipeline.is_uncertain(reading) and not right
        n = len(plates)
        print(f'  {name:<22} {ok / n:.3f}  ({ok}/{n}); flagged uncertain {flagged}, catching {caught} of {n - ok} wrong')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=os.path.join(ROOT, 'datasets', 'plates'))
    parser.add_argument('--split', default='test', choices=['test', 'valid', 'all'])
    parser.add_argument('--ocr-engine', default=None, choices=['fast-plate-ocr', 'easyocr', 'tesseract'])
    parser.add_argument('--independent', action='store_true',
                        help='also check OCR and detection on a different dataset (downloads 22 MB)')
    parser.add_argument('--india', action='store_true',
                        help='also read the held-out Indian test plates (downloads 6 MB; needs pyarrow)')
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.data_dir, 'data.yaml')):
        from train_plate_detector import download_dataset
        download_dataset()

    import app as pipeline
    if args.ocr_engine:
        pipeline.app.config['OCR_ENGINE'] = args.ocr_engine
        fast = args.ocr_engine == 'fast-plate-ocr'
        pipeline.app.config['OCR_PAD'] = 0.05 if fast else 0.0
        pipeline.app.config['OCR_MIN_CONFIDENCE'] = 0.7 if fast else 0.5

    splits = ['test', 'valid'] if args.split == 'all' else [args.split]
    labels = json.load(open(os.path.join(ROOT, 'benchmark', 'plate_text.json')))['plates']
    labels = {(p['split'], p['image'], tuple(p['box'])): p['text'] for p in labels if p['text']}

    conf = pipeline.app.config['DETECTION_CONFIDENCE']
    # (label, require_vehicle, min_confidence) -> [tp, fp, fn]
    on_vehicle = pipeline.app.config['REQUIRE_VEHICLE']
    variants = [
        ('YOLO default (conf 0.25)', False, 0.25),
        (f'conf {conf:.2f}', False, conf),
        (f'conf {conf:.2f} + on-vehicle filter', True, conf),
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
                reading = pipeline.read_plate(pipeline.plate_crop(image, g))
                text = reading['text']
                errors, length = char_errors(text, accepted)
                ocr_rows.append((text in accepted, errors, length, pipeline.is_uncertain(reading)))
                # Full pipeline.
                e2e_n += 1
                if j in pairs:
                    e2e = pipeline.read_plate(pipeline.plate_crop(image, preds[pairs[j]]['box']))
                    e2e_ok += e2e['text'] in accepted

    print(f"Split: {args.split}   OCR engine: {pipeline.app.config['OCR_ENGINE']}\n")
    print('Plate detection (IoU >= 0.5)')
    for v in variants:
        label, (tp, fp, fn) = v[0] + (' (app)' if v[1:] == (on_vehicle, conf) else ''), det[v]
        print(f'  {label:<32} precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}'
              f'  (TP {tp}, FP {fp}, FN {fn})')

    n = len(ocr_rows)
    exact = sum(r[0] for r in ocr_rows)
    errs, chars = sum(r[1] for r in ocr_rows), sum(r[2] for r in ocr_rows)
    print(f'\nOCR on {n} labelled plates')
    print(f'  exact plate accuracy  {exact / n:.3f}  ({exact}/{n})')
    print(f'  character accuracy    {1 - errs / chars:.3f}')
    print(f'\nEnd to end (detected and read correctly)  {e2e_ok / max(e2e_n, 1):.3f}  ({e2e_ok}/{e2e_n})')

    flagged = [r for r in ocr_rows if r[3]]
    clear = [r for r in ocr_rows if not r[3]]
    wrong = n - exact
    print('\n"Uncertain" flag (low confidence or OCR models disagree)')
    print(f'  flagged {len(flagged)}/{n} readings, catching {sum(not r[0] for r in flagged)} of {wrong} wrong readings')
    if clear:
        print(f'  unflagged readings exactly right: {sum(r[0] for r in clear) / len(clear):.3f}'
              f'  ({sum(r[0] for r in clear)}/{len(clear)})')

    if args.independent:
        independent_ocr(pipeline)
        independent_detection(pipeline)
    if args.india:
        india_ocr(pipeline)


if __name__ == '__main__':
    main()
