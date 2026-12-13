# Number Plate Detection (DATA 606 Capstone Project)

![Python 3.10–3.12](https://img.shields.io/badge/python-3.10–3.12-3776ab) ![Detector: YOLO26s](https://img.shields.io/badge/detector-YOLO26s-257de0) ![Reader: fast-plate-ocr](https://img.shields.io/badge/reader-fast--plate--ocr-00b894) ![Web app: Flask](https://img.shields.io/badge/web%20app-Flask-666666)

Automatic licence-plate recognition: upload a photo of a vehicle and get back its plate number, a close-up of each plate, and the photo with plates outlined.

| Plates read exactly right | Indian plates read exactly right | Detection precision / recall on 882 unseen photos |
| :---: | :---: | :---: |
| **96%** (was 26%) | **87%** (was 28%) | **0.99 / 0.98** (was 0.77 / 0.84) |

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/example_dark.png">
  <img src="docs/images/example_light.png" alt="The sample photo with its plate outlined, the plate close-up, and the reading FAG643 with region Lithuania" width="720">
</picture></p>

## How it works

```mermaid
flowchart LR
    A[Uploaded photo] --> B[YOLO26s detector<br>finds plates]
    B --> C[Plate close-up]
    C --> I[Indian plate reader]
    I --> J{Fits an Indian<br>plate format?}
    J -- yes --> K{Every character<br>sure?}
    J -- no --> D[Main plate reader<br>text and region]
    C --> E[Two check readers]
    D --> F{All three agree and<br>every character is sure?}
    E --> F
    K -- yes --> G
    K -- no --> H
    F -- yes --> G[Confident reading<br>green]
    F -- no --> H[Uncertain reading<br>orange, with alternatives]
```

The pipeline has four steps:

1. **Detect**: a YOLO26s model finds licence plates. It is trained on 3,369 photos from two public datasets, and the weights ship in `static/models/plate_detector.pt`. Plates with detector confidence below 0.35 are dropped.
2. **Read**: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), a small neural network trained only on licence plates, reads each plate and guesses its country or region.
3. **Indian plates**: a copy of the reader fine-tuned on Indian and blurry plates reads the plate first. If its reading fits an Indian plate format, it is used. Letters and digits are forced into the positions the format allows, which fixes mix-ups like `8`/`B` and `0`/`D`.
4. **Double-check**: for other plates, two more plate-reading models read the same plate. If any of the three disagree, or the reader is unsure of a character, the reading is flagged as uncertain and the other readings are shown.

## Results

All figures come from `python evaluate.py`, at the settings the app uses.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/reading_accuracy_dark.png">
  <img src="docs/images/reading_accuracy_light.png" alt="Bar chart: the plate reader reads 96% of benchmark plates exactly right against 26% for EasyOCR; detected and read right 93% against 20%; 98% against 16% on the second dataset" width="720">
</picture></p>

**Reading the plate text**, on plates whose text was transcribed by hand:

| | Plate reader (app default) | EasyOCR (previous default) |
| --- | --- | --- |
| Whole plate exactly right, 74 plates (`benchmark/plate_text.json`) | **96%** (71/74) | 26% (19/74) |
| Characters correct, same 74 plates | **99.2%** | 64% |
| Detected *and* read exactly right, same 74 plates | **93%** (69/74) | 20% (15/74) |
| Whole plate exactly right, 50 plates from a second dataset (`benchmark/plate_text_independent.json`) | **98%** (49/50) | 16% (8/50) |

The remaining errors are characters that look alike, such as `O`/`0` and `U`/`V`. Both benchmarks use public photos, so some of them may have been in the plate reader's own training data.

**The "uncertain" flag.** On the 74-plate benchmark it flags 9 readings, which include all 3 wrong ones; the 65 unflagged readings are all right. On the 50-plate set it flags 1 reading, the only wrong one. Across the plates read by the global reader, no wrong reading had the three models in agreement. The main model's confidence alone caught only 2 of the 5 wrong readings.

### Indian and blurry plates

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/india_dark.png">
  <img src="docs/images/india_light.png" alt="Bar chart: on 132 held-out Indian plates, exact readings go from 28% with the original reader to 49% with the format rule and 87% with the fine-tuned reader; shrunk to 20 px and blurred, from 2% to 4% to 50%; shrunk to 14 px, from 0% to 0% to 10%" width="720">
</picture></p>

Photos taken from far away or with digital zoom give plates that are small, blurred and over-compressed. The original reader also had little Indian training data. Two changes target this:

- **A plate-format rule** (`plate_formats.py`). An Indian plate is a state code, a 1–2 digit district, 0–3 letters and 4 digits (`MH 12 AB 1234`), or the Bharat series (`22 BH 1234 AA`). For each layout the reader picks the most likely letter or digit in every position and keeps the most likely layout overall. Plates that do not look Indian are left alone.
- **A fine-tuned reader** (`train_plate_reader.py`, `static/models/plate_reader_india.onnx`). It starts from the main reader and trains for 2,000 steps on synthetic Indian plates (`plate_synth.py`), on real Indian plate photos, and on other countries' plates. Most training images are degraded on the fly: shrunk, blurred, compressed, upscaled and re-lit. On the other countries' plates it is trained to keep the original model's answers, so it does not forget them.

Measured with `python evaluate.py --india` on 132 Indian plates (271 photos) that were held out of training by plate number:

| | Original reader | + format rule | + fine-tuned reader (app default) |
| --- | --- | --- | --- |
| As photographed | 28% (77/271) | 49% (132/271) | **87%** (235/271) |
| Shrunk to 20 px tall and blurred | 2% (5/271) | 4% (11/271) | **50%** (135/271) |
| Shrunk to 14 px tall and blurred | 0% | 0% | **10%** (26/271) |

On Indian plates the uncertain flag uses the reader's own confidence, since the global check readers misread most of them. As photographed it flags 59 readings and catches 32 of the 36 wrong ones. At 20 px it catches 134 of 136. The routing leaves non-Indian plates with the global reader: none of the 74 Roboflow plates was routed, and on the 50-plate set only its three Indian plates were, all read correctly (one more than before).

The blurred versions use the same kind of damage as the training augmentation, so they show what the model has learned to undo rather than every way a real photo can be blurred. Plates under about 15 px tall are still mostly unreadable, and are flagged as uncertain.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/detection_dark.png">
  <img src="docs/images/detection_light.png" alt="Bar chart: on 882 unseen photos precision rises from 0.77 to 0.99 and recall from 0.84 to 0.98; on the Roboflow test split precision rises from 0.93 to 0.98 and recall stays at 0.87" width="720">
</picture></p>

**Plate detection** (a detection counts if it overlaps a real plate by IoU ≥ 0.5):

| Test photos | Shipped detector (precision / recall) | Previous detector: YOLOv8n, 245 photos |
| --- | --- | --- |
| 882 photos from the second dataset's test split | **0.99 / 0.98** | 0.77 / 0.84 |
| Roboflow test split, 35 photos, 45 plates | **0.98 / 0.87** | 0.93 / 0.87 |
| Roboflow test + valid, 129 plates | **0.97 / 0.90** | 0.90 / 0.87 |

Neither test split was used for training. The Roboflow valid split selected the best training epoch and the confidence cut-off. On the Roboflow test split the new detector makes 1 false detection where the previous one made 3, and all 23 readable plates are detected and read correctly (22 before).

**What was tried and not adopted**

| Idea | Result |
| --- | --- |
| Super-resolution (Swin2SR ×4) before reading | No gain: 119 of 124 plates right with and without it. On plates shrunk to half size, 75 against 73. It adds seconds per plate. |
| YOLO26n trained on the original 245 photos only | No better than YOLOv8n (test precision 0.92, recall 0.80). The extra data made the difference, not the architecture. |
| YOLO26n (smaller, 5 MB) trained on the full 3,369 photos | Good on the 882-photo set (0.99 / 0.98) but weaker on the Roboflow test split (0.92 / 0.76), so the larger YOLO26s (20 MB) is shipped. |
| A vision-language model (Qwen2-VL-2B) as a second reader | 27 of the first 31 plates right, at about 100 seconds per plate on a laptop; the run was stopped there. |
| Majority vote of the three plate readers | Same accuracy as the main reader alone (119 of 124), so the extra readers are used only to flag doubt. |
| Keeping only plates that sit on a detected vehicle | Removed no false detections on the Roboflow splits with the new detector, and lost a few real plates in close-ups from the second dataset. It is still available as `REQUIRE_VEHICLE=1`. |
| Crop padding, contrast enhancement and sharpening for EasyOCR | No gain. |

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/plate_size_dark.png">
  <img src="docs/images/plate_size_light.png" alt="Bar chart: exact readings fall from 96% at full size to 59% at half size and 27% at one third; super-resolution gives 96%, 60% and 27%" width="720">
</picture></p>

**Known limits.** Small plates are the main weakness (see also the Indian results above): when benchmark plates are shrunk to half size, exact readings fall from 96% to about 60%, and super-resolution does not recover them. The second dataset is mostly Vietnamese plates plus Open Images photos, so the detection figures say less about other countries.

## Using the web app

1. Install Python 3.10–3.12.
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

The first request downloads the three plate-reading models (about 15 MB in total, once). Later requests take well under a second on a laptop CPU.

Each detected plate is shown as a card with its close-up, the reading, the guessed region, and the detection and OCR confidence. Confident readings are green. Uncertain ones are orange, end in `?` on the photo, list the other models' readings under "Could also be", and should be checked against the close-up.

### Reading Indian plates

The Indian plate reader is on by default and ships with the repo (`static/models/plate_reader_india.onnx`), so there is nothing extra to install. Upload a photo as usual. Every plate is first read by the Indian reader, and if that reading fits an Indian format (`MH 12 AB 1234`, `DL 3C AB 1234`, `22 BH 1234 AA`) it is used:

- the card shows **India** as the region;
- the reading is uncertain (orange) when the reader is less than 70% sure of any character. There is no "Could also be" list, because the global readers misread most Indian plates;
- plates that do not fit an Indian format go to the global reader as before.

From the JSON API an Indian plate looks like this:

```json
{"plates": [{"text": "AP32AN1866", "region": "India", "uncertain": true,
             "ocr_confidence": 0.272, "alternatives": [], ...}]}
```

To read plates from Python, on a whole photo or on a photo of just the plate:

```python
import cv2
import app

for plate in app.analyse(cv2.imread('car.jpg')):            # detect, then read
    print(plate['text'], plate['region'], plate['uncertain'])

print(app.read_plate(cv2.imread('plate_closeup.jpg')))      # read a plate crop
# {'text': 'MH03AR5549', 'confidence': 0.36, 'region': 'India', 'alternatives': []}
```

Settings (environment variables):

| To | Set |
| --- | --- |
| Treat every plate as Indian, even when the reading is a poor fit (only for photos you know are Indian: it garbles other plates, e.g. `FAG643` becomes `GA66430`) | `PLATE_FORMAT=india` |
| Turn the Indian reader off, keeping the format rule | `PLATE_OCR_INDIA_MODEL=` (empty) |
| Turn off both the Indian reader and the format rule | `PLATE_FORMAT=any` |
| Use a reader you trained yourself | `PLATE_OCR_INDIA_MODEL=path/to/model.onnx` (with its `.yaml` beside it) |

For example: `PLATE_FORMAT=india PORT=5001 python app.py`.

**Getting a readable photo.** Readings get unreliable once the plate is less than about 20 px tall in the image, and below about 15 px most are wrong (see [Indian and blurry plates](#indian-and-blurry-plates)). Use the original camera file rather than one forwarded through a messaging app, which compresses it. Prefer moving closer or using the camera's optical zoom over digital zoom or cropping. Several shots of the same car give several chances at a confident reading.

To re-train the Indian reader on your own or more data, see `train_plate_reader.py` under [Evaluating and re-training](#evaluating-and-re-training).

### JSON API

```sh
curl -F "input_img=@car.jpg" http://localhost:5000/api/detect
```

```json
{"plates": [{"text": "FAG643", "uncertain": false, "alternatives": [],
             "region": "Lithuania",
             "detection_confidence": 0.78, "ocr_confidence": 1.0,
             "box": [148, 170, 309, 285]}]}
```

`box` is `[x1, y1, x2, y2]` in pixels of the uploaded image. `alternatives` lists different readings from the check models, and `region` is `null` when the reader is not sure of it. Errors return `{"error": "..."}` with status 400 (bad upload) or 500 (missing model weights).

### Settings

All optional, as environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DETECTION_CONFIDENCE` | `0.35` | Minimum detector confidence for a plate |
| `REQUIRE_VEHICLE` | `0` | `1` drops plates that are not on a detected vehicle |
| `OCR_ENGINE` | `fast-plate-ocr` | or `easyocr`, `tesseract` (general-purpose OCR, much less accurate here) |
| `PLATE_OCR_MODEL` | `cct-s-v2-global-model` | fast-plate-ocr model that reads non-Indian plates (a model name, or an `.onnx` path with its `.yaml` beside it) |
| `PLATE_OCR_INDIA_MODEL` | `static/models/plate_reader_india.onnx` | Reader fine-tuned for Indian plates; empty to disable |
| `PLATE_FORMAT` | `auto` | `auto` applies the Indian format rule to plates that look Indian; `india` to every plate; `any` never |
| `PLATE_OCR_CHECK_MODELS` | `cct-xs-v2-global-model,cct-s-v1-global-model` | Models that double-check each reading; empty to disable |
| `OCR_MIN_CONFIDENCE` | `0.7` | Readings whose least certain character is below this are flagged uncertain (`0.5` for the other engines) |
| `OCR_PAD` | `0.05` | Margin added around a plate before reading, as a fraction of its size (`0` for the other engines) |
| `PLATE_MODEL_PATH` | `static/models/plate_detector.pt` | Detector weights |
| `TESSERACT_CMD` | `tesseract` on `PATH` | Only for `OCR_ENGINE=tesseract` |
| `PORT` | `5000` | Development server only |
| `SECRET_KEY` | development placeholder | Set it in production |

## Evaluating and re-training

```sh
python evaluate.py                 # Roboflow test split; --split valid|all, --ocr-engine easyocr|tesseract
python evaluate.py --independent   # also the second dataset: 50 labelled plates and 882 photos
python evaluate.py --india         # also 132 held-out Indian plates, sharp and blurred (needs pyarrow)
python train_plate_detector.py --device mps   # or cuda / cpu; --no-extra-data, --model, --epochs
python train_plate_reader.py --device mps     # Indian plate reader; needs onnx onnx2torch onnxslim pyarrow
```

Datasets are downloaded to `datasets/` on first use. Re-run `evaluate.py` after any change to the model or its settings.

`train_plate_detector.py` builds the training set, trains from `yolo26s.pt` for 25 epochs and copies the best weights to `static/models/plate_detector.pt`. The training set is:

- the 245 Roboflow training photos, which label plates and vehicles;
- 3,124 training photos from the second dataset, which labels plates only. A COCO-pretrained YOLO11m model adds the vehicle labels (pseudo-labelling). That dataset has three large groups of near-identical Vietnamese photos, so each group is capped at 700.

The shipped run took about 3 hours on an Apple M5 laptop with 16 GB of memory; `--model yolo26n.pt` halves that. Its plots are in `plate_detector_run/`:

<p align="center"><img src="plate_detector_run/results.png" alt="Training and validation loss, precision, recall and mAP over the 25 training epochs" width="720"></p>

The README charts are drawn by `python docs/make_figures.py` (needs `matplotlib`).

`train_plate_reader.py` fine-tunes the Indian plate reader (about 50 minutes for 3,000 steps on an Apple M5; the best validation score came at step 2,000). It converts fast-plate-ocr's ONNX model to PyTorch, trains it, and writes the new weights back into a copy of the ONNX file, so the app loads it like any fast-plate-ocr model. The Indian plates are split by plate number into train (70%), valid (15%) and test (15%) parts.

The OCR benchmark `benchmark/plate_text.json` covers all 129 plate boxes in the Roboflow test and valid splits. 74 have transcribed text; `text` lists every accepted reading where a character is ambiguous (for example `VI47JAR` or `V147JAR`). The other 55 are `null`: too small or blurred to read, cut off, non-Latin, or car badges rather than plates. `benchmark/plate_text_independent.json` holds 50 plates from the second dataset's test split, none of which appear in the Roboflow dataset.

To use EasyOCR or Tesseract, install the optional packages listed in `requirements.txt` (and the Tesseract program for the latter).

## Tests

```sh
pytest
```

Most tests use a fake detector, covering upload errors, the optional vehicle filter, the confidence cut-off, uncertain flags and the JSON API. `test_real_model_finds_and_reads_plate` runs the shipped detector and plate reader on `tests/data/car.jpg` and expects `FAG643`. `tests/test_plate_formats.py` checks the plate-format rule, and two tests check that drawn Indian plates go to the Indian reader. The EasyOCR and Tesseract tests are skipped if those are not installed.

## Repository layout

| Path | What it is |
| --- | --- |
| `app.py`, `config.py`, `templates/` | Flask web app and JSON API |
| `static/models/plate_detector.pt` | Trained plate-detector weights used by the app |
| `evaluate.py`, `benchmark/` | Evaluation script and two sets of hand-labelled plate text |
| `train_plate_detector.py` | Re-trains the plate detector |
| `static/models/plate_reader_india.onnx` | Plate reader fine-tuned for Indian and blurry plates |
| `train_plate_reader.py`, `plate_synth.py` | Fine-tunes the Indian plate reader; synthetic plates and blur simulation |
| `plate_formats.py` | Plate-format rule (Indian formats) |
| `plate_detector_run/` | Metrics and plots of the training run behind the shipped weights |
| `docs/` | README charts and the script that draws them |
| `tests/` | pytest tests and a sample image |
| `number_plate_detection.ipynb` | Phase 1: data loading and plate detector training (Colab) |
| `number_plate_detection_phase2.ipynb` | Phase 2: plate cropping, contour segmentation, first character model |
| `number_plate_detection_Final.ipynb` | Notebook pipeline: plate detector + YOLO character detector |
| `train/`, `train2/`, `validated images/` | Plots from the notebook training runs (plate detector, character detector) |
| `data.yaml` | Dataset config of the notebook's character detector |

The notebook's character detector (66 classes, `train2/`) reaches mAP50 0.31 after 20 epochs, which is too weak for reading plates, so the app uses a dedicated plate reader instead.

## Further improvements

- **Small and distant plates**: train and run the detector at a higher resolution, and add small-plate photos to the training set.
- **Format rules for more countries**, using the predicted region to settle `O`/`0`-style confusions.
- **Real blurry Indian photos with known plate numbers**, to measure and train on real zoom blur instead of simulated blur.
- **Video**: track plates across frames and combine the readings.
- **A benchmark from more countries**, with photos known to be outside the plate reader's training data.

## Datasets and models

- License Plates (Roboflow, `samrat-sahoo/license-plates-f8vsn` v3, CC BY 4.0): 245 train, 70 valid and 35 test images; classes `license-plate` and `vehicle`.
- License Plate Object Detection (Hugging Face, `keremberke/license-plate-object-detection`, CC BY 4.0): 6,176 train, 1,765 valid and 882 test images; plates only.
- Indian Number Plate (Hugging Face, `zenitsu09/indian-number-plate`): 1,709 plate crops with plate text, used to fine-tune and test the Indian plate reader. **No licence is stated on the dataset page**; check its terms before redistributing the fine-tuned reader.
- Character detection, used by the notebooks: <https://universe.roboflow.com/alphabettraining/character-detection-iis85/dataset/2> (CC BY 4.0)
- Plate reader: fast-plate-ocr (MIT licence); the Indian reader is fine-tuned from its `cct-s-v2-global-model`. Detector: Ultralytics YOLO26 (AGPL-3.0).
