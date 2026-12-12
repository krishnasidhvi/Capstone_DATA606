# Number Plate Detection (DATA 606 Capstone)

Automatic licence-plate recognition: upload a photo of a vehicle and get back its plate number, a close-up of each plate, and the photo with plates outlined.

The pipeline has three steps:

1. **Detect**: a YOLOv8n model, fine-tuned on the Roboflow *License Plates* dataset, finds licence plates and vehicles. The weights ship in `static/models/plate_detector.pt`.
2. **Filter**: a plate is kept only if its confidence is at least 0.35 and it sits on the lower part of a detected vehicle. This removes signs and posters that look like plates. Photos where no vehicle is detected, such as plate close-ups, keep every plate.
3. **Read**: EasyOCR reads each plate, keeping only the large characters so state names and dealer frames are ignored. Readings with OCR confidence below 0.5 are flagged as uncertain.

## Results

Measured with `python evaluate.py` on the dataset's held-out **test** split (35 photos, 45 plates). The shipped weights were selected on the valid split, so test is the unbiased figure.

**Plate detection** (a detection counts if it overlaps a real plate by IoU ≥ 0.5):

| Setting | Precision | Recall |
| --- | --- | --- |
| YOLO defaults (confidence ≥ 0.25) | 0.82 | 0.89 |
| + plate must be on a vehicle | 0.87 | 0.89 |
| + confidence ≥ 0.35 (**app default**) | **0.93** | **0.87** |

Across test and valid together (129 plates), the app default scores precision 0.90 and recall 0.87. With YOLO's own metrics on the test split, the plate class has mAP50 0.90 and mAP50-95 0.70. YOLO's validation output reports precision 0.97 at a different operating point; the table above uses the thresholds the app actually applies.

**Reading the plate text**, on 74 plates whose text was transcribed by hand (`benchmark/plate_text.json`):

| | EasyOCR (app default) | Tesseract |
| --- | --- | --- |
| Characters correct | **64%** | 17% |
| Whole plate exactly right | **26%** (19/74) | 4% (3/74) |
| End to end: detected *and* read exactly right | 20% (15/74) | 8% (6/74) |

OCR confidence is a useful signal. Readings at or above 0.5, the threshold for the "uncertain" flag, are exactly right 60% of the time (30 of 74 plates), against 26% for all readings. Readings at or above 0.9 are right 80% of the time.

**Known limits.** Most errors come from the plate images being small: the dataset photos are 416×416 px and many plates are under 40 px tall. Other errors are characters that look alike (`O`/`0`, `I`/`1`, `2`/`Z`), and signs that overlap a car can still be detected as plates. Full-resolution photos should read better than these benchmark figures, but that hasn't been measured. Trying crop padding, contrast enhancement (CLAHE) and sharpening before OCR did not improve the benchmark.

## Using the web app

1. Install Python 3.10–3.12. Tesseract is only needed for `OCR_ENGINE=tesseract`.
2. Install dependencies:

   ```sh
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Start the server and open <http://localhost:5000>:

   ```sh
   python app.py                     # development
   gunicorn app:app --log-file=-     # production (see Procfile)
   ```

   On macOS, port 5000 is taken by AirPlay Receiver: run `PORT=5001 python app.py` and open <http://localhost:5001>.

The first request downloads EasyOCR's models (about 100 MB, once) and takes a few seconds. Later requests take well under a second on a laptop CPU.

Each detected plate is shown as a card with its close-up, the reading, and the detection and OCR confidence. Confident readings are green; uncertain ones are orange, end in `?` on the photo, and should be checked against the close-up.

### JSON API

```sh
curl -F "input_img=@car.jpg" http://localhost:5000/api/detect
```

```json
{"plates": [{"text": "FAG643", "uncertain": false,
             "detection_confidence": 0.923, "ocr_confidence": 0.946,
             "box": [158, 173, 305, 274]}]}
```

`box` is `[x1, y1, x2, y2]` in pixels of the uploaded image. Errors return `{"error": "..."}` with status 400 (bad upload) or 500 (missing model weights).

### Settings

All optional, as environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DETECTION_CONFIDENCE` | `0.35` | Minimum detector confidence for a plate |
| `REQUIRE_VEHICLE` | `1` | `0` keeps plates that are not on a vehicle |
| `OCR_MIN_CONFIDENCE` | `0.5` | Readings below this are flagged uncertain |
| `OCR_ENGINE` | `easyocr` | or `tesseract` |
| `PLATE_MODEL_PATH` | `static/models/plate_detector.pt` | Detector weights |
| `TESSERACT_CMD` | `tesseract` on `PATH` | Only for `OCR_ENGINE=tesseract` |
| `PORT` | `5000` | Development server only |
| `SECRET_KEY` | development placeholder | Set it in production |

## Evaluating and re-training

```sh
python evaluate.py                       # test split; --split valid|all, --ocr-engine tesseract
python train_plate_detector.py --epochs 30 --device mps   # or cuda / cpu
```

Both download the dataset to `datasets/plates/` on first use. `evaluate.py` prints the detection, OCR and end-to-end tables above, plus OCR accuracy at several confidence thresholds. `train_plate_detector.py` trains from `yolov8n.pt`, copies the best weights to `static/models/plate_detector.pt`, and reports test-set metrics. Re-run `evaluate.py` after any change to the model or its settings.

The OCR benchmark (`benchmark/plate_text.json`) covers all 129 plate boxes in the test and valid splits. 74 have transcribed text; `text` lists every accepted reading where a character is ambiguous (for example `VI47JAR` or `V147JAR`). The other 55 are `null`: too small or blurred to read, cut off, non-Latin, or car badges rather than plates.

## Tests

```sh
pytest
```

Most tests use a fake detector, covering upload errors, the vehicle filter, the confidence cut-off, uncertain flags and the JSON API. `test_real_model_finds_and_reads_plate` runs the shipped model and EasyOCR on `tests/data/car.jpg` and expects `FAG643`. The Tesseract test is skipped if Tesseract is not installed.

## Repository layout

| Path | What it is |
| --- | --- |
| `app.py`, `config.py`, `templates/` | Flask web app and JSON API |
| `static/models/plate_detector.pt` | Trained plate-detector weights used by the app |
| `evaluate.py`, `benchmark/` | Evaluation script and hand-labelled plate text |
| `train_plate_detector.py` | Re-trains the plate detector |
| `plate_detector_run/` | Metrics and plots of the training run behind the shipped weights |
| `tests/` | pytest tests and a sample image |
| `number_plate_detection.ipynb` | Phase 1: data loading and plate detector training (Colab) |
| `number_plate_detection_phase2.ipynb` | Phase 2: plate cropping, contour segmentation, first character model |
| `number_plate_detection_Final.ipynb` | Notebook pipeline: plate detector + YOLO character detector |
| `train/`, `train2/`, `validated images/` | Plots from the notebook training runs (plate detector, character detector) |
| `data.yaml` | Dataset config of the notebook's character detector |

The notebook's character detector (66 classes, `train2/`) reaches mAP50 0.31 after 20 epochs, which is too weak for reading plates, so the app uses OCR instead.

## Further improvements

- **More training data**, plus photos of signs with no plate labels, to raise detection precision and recall.
- **A larger detector** (YOLOv8s or YOLO11s).
- **A plate-specific OCR model**, and checking readings against known plate formats to fix `O`/`0`-style confusions.
- **A benchmark of full-resolution photos** with known plate text.

## Datasets

- License Plates (Roboflow, `samrat-sahoo/license-plates-f8vsn` v3, CC BY 4.0): 245 train, 70 valid and 35 test images; classes `license-plate` and `vehicle`.
- Character detection: <https://universe.roboflow.com/alphabettraining/character-detection-iis85/dataset/2> (CC BY 4.0)
