# Number Plate Detection (DATA 606 Capstone Project)

[![Live demo: try it in your browser](https://img.shields.io/badge/live%20demo-try%20it%20in%20your%20browser-e8590c?style=for-the-badge)](https://krishnasidhvi.github.io/Capstone_DATA606/)

[![Tests](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/tests.yml) [![Test coverage of the app](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkrishnasidhvi%2FCapstone_DATA606%2Fbadges%2Fcoverage.json)](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/tests.yml) [![Mutation score: share of deliberate changes to the code the tests catch](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkrishnasidhvi%2FCapstone_DATA606%2Fbadges%2Fmutation.json)](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/mutation.yml) [![Demo deployment](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/pages.yml) [![Latest release](https://img.shields.io/github/v/release/krishnasidhvi/Capstone_DATA606?label=release&color=2ea44f)](https://github.com/krishnasidhvi/Capstone_DATA606/releases/latest) [![License: AGPL-3.0](https://img.shields.io/github/license/krishnasidhvi/Capstone_DATA606)](LICENSE) [![Python versions tested in CI](https://img.shields.io/badge/dynamic/yaml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkrishnasidhvi%2FCapstone_DATA606%2Fmain%2F.github%2Fworkflows%2Ftests.yml&query=%24.jobs.pytest.strategy.matrix.python-version&label=python&logo=python&logoColor=white&color=3776ab)](https://github.com/krishnasidhvi/Capstone_DATA606/actions/workflows/tests.yml) ![Detector: YOLO26s](https://img.shields.io/badge/detector-YOLO26s-257de0) ![Reader: fast-plate-ocr](https://img.shields.io/badge/reader-fast--plate--ocr-00b894) ![Web app: Flask](https://img.shields.io/badge/web%20app-Flask-666666)

Automatic licence-plate recognition: upload a photo of a vehicle and get back its plate number, a close-up of each plate, and the photo with plates outlined. It also reads plates from video and camera streams. A logged-in **traffic desk** keeps a searchable log of readings, with a dashboard, a watch-list, and a queue where people check uncertain readings. The interface is in English and Hindi.

> **Live demo: <https://krishnasidhvi.github.io/Capstone_DATA606/>** ([हिन्दी में](https://krishnasidhvi.github.io/Capstone_DATA606/?lang=hi))
> Upload a photo of a vehicle and read its number plates, including Indian plates. Nothing to install, and the photo never leaves your device.

| Plates read exactly right | Indian plates read exactly right | Detection precision / recall on 882 unseen photos |
| :---: | :---: | :---: |
| **96%** (was 26%) | **87%** (was 28%) | **0.98 / 0.99** (was 0.77 / 0.84) |

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/example_dark.png">
  <img src="docs/images/example_light.png" alt="The sample photo with its plate outlined, the plate close-up, and the reading FAG643 with region Lithuania" width="720">
</picture></p>

## What's new

This release turns the plate reader into a tool for traffic management in India:

| Change | Result | Details |
| --- | --- | --- |
| Indian format rule checks real state and district codes, including Telangana's `TG` | Blurred 20 px Indian plates: 50% → 51% read right | [Indian and blurry plates](#indian-and-blurry-plates) |
| Large photos are also scanned in full-resolution tiles | Plates found in large frames: 82% → 100% | [Large photos and video](#large-photos-and-video) |
| Video files, webcams and camera streams, with readings combined across frames | Blurred 20 px plates: 54% from one frame → 66% from eight | [Video and camera streams](#video-and-camera-streams) |
| Vehicle type for each plate (car, motorcycle, bus, truck, bicycle) | | [How it works](#how-it-works) |
| Traffic desk for staff: logging, search, CSV export, dashboard, review queue, watch-list alerts | | [Traffic desk](#traffic-desk) |
| Log-in with three roles, audit log, 30-day retention, rate limits, forgery protection, API keys | | [Privacy and lawful use](#privacy-and-lawful-use) |
| Hindi interface and a layout that works on phones | | [Using the web app](#using-the-web-app) |
| A public demo page, in English and Hindi, that runs the models in the visitor's browser | Same readings as the app on 393 of 400 test plates | [Try it online](#try-it-online) |
| Docker image with HTTPS through Caddy; detector export to ONNX, OpenVINO and TensorRT | Detector 1.3× faster with ONNX, 1.6× with OpenVINO | [Deploying](#deploying) |

Earlier releases added the YOLO26s detector, the plate-specific reader and the fine-tuned Indian reader.

## How it works

```mermaid
flowchart LR
    A[Photo, video frame<br>or camera stream] --> B[YOLO26s detector<br>finds plates<br>whole image + tiles]
    B --> C[Plate close-up]
    B --> V[Vehicle type<br>YOLO26n]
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
    G --> L[(Traffic desk log<br>search, alerts)]
    H --> R[Review queue:<br>a person checks]
    R --> L
```

Readings reach the traffic desk log only on the logged-in desk, through `video.py --log`, or through the API with a key. The public page stores nothing. On video, each plate is followed across frames and its readings are combined by a vote.

The pipeline has four steps:

1. **Detect**: a YOLO26s model finds licence plates. It is trained on 3,369 photos from two public datasets, and the weights ship in `static/models/plate_detector.pt`. Plates with detector confidence below 0.35 are dropped.
2. **Read**: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), a small neural network trained only on licence plates, reads each plate and guesses its country or region.
3. **Indian plates**: a copy of the reader fine-tuned on Indian and blurry plates reads the plate first. If its reading fits an Indian plate format, it is used. Letters and digits are forced into the positions the format allows, which fixes mix-ups like `8`/`B` and `0`/`D`.
4. **Double-check**: for other plates, two more plate-reading models read the same plate. If any of the three disagree, or the reader is unsure of a character, the reading is flagged as uncertain and the other readings are shown.

Two extras run alongside:

- **Large photos are also scanned in tiles.** On a photo much bigger than 640 px, the detector also scans overlapping 640 px tiles at full resolution, so distant plates are not shrunk away. The duplicate boxes are then merged.
- **Each plate gets the type of vehicle it is on** (car, motorcycle, bus, truck, bicycle), from a standard COCO-trained YOLO26n model.

## Results

All figures come from `python evaluate.py` (with `--independent`, `--india`, `--tiles` or `--video` where noted), at the settings the app uses.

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
  <img src="docs/images/india_light.png" alt="Bar chart: on 132 held-out Indian plates, exact readings go from 28% with the original reader to 49% with the format rule and 87% with the fine-tuned reader; shrunk to 20 px and blurred, from 2% to 4% to 51%; shrunk to 14 px, from 0% to 0% to 10%" width="720">
</picture></p>

Photos taken from far away or with digital zoom give plates that are small, blurred and over-compressed. The original reader also had little Indian training data. Two changes target this:

- **A plate-format rule** (`plate_formats.py`). An Indian plate is a state code, a 1–2 digit district, 0–3 letters and 4 digits (`MH 12 AB 1234`), or the Bharat series (`22 BH 1234 AA`). The state code must be one of the 41 in use, including `TG` for Telangana, and the district must exist in that state (for example `KA 01`–`KA 71`, `DL 1`–`DL 13`). For each layout the reader picks the most likely letter or digit in every position and keeps the most likely layout overall. Plates that do not look Indian are left alone.
- **A fine-tuned reader** (`train_plate_reader.py`, `static/models/plate_reader_india.onnx`). It starts from the main reader and trains for 2,000 steps on synthetic Indian plates (`plate_synth.py`), on real Indian plate photos, and on other countries' plates. Most training images are degraded on the fly: shrunk, blurred, compressed, upscaled and re-lit. On the other countries' plates it is trained to keep the original model's answers, so it does not forget them.

Measured with `python evaluate.py --india` on 132 Indian plates (271 photos) that were held out of training by plate number:

| | Original reader | + format rule | + fine-tuned reader (app default) |
| --- | --- | --- | --- |
| As photographed | 28% (77/271) | 49% (132/271) | **87%** (235/271) |
| Shrunk to 20 px tall and blurred | 2% (5/271) | 4% (11/271) | **51%** (138/271) |
| Shrunk to 14 px tall and blurred | 0% | 0% | **10%** (27/271) |

On Indian plates the uncertain flag uses the reader's own confidence, since the global check readers misread most of them. As photographed it flags 59 readings and catches 32 of the 36 wrong ones. At 20 px it catches 132 of 133. The routing leaves non-Indian plates with the global reader: none of the 74 Roboflow plates was routed, and on the 50-plate set only its three Indian plates were, all read correctly (one more than before).

The district check was added last. On the test plates it adds 3 correct readings at 20 px (135 to 138) and 1 at 14 px, and changes nothing as photographed. Six labels in the Indian dataset fall outside any real district (for example `DL40NA7238` and `ML111909`), so that dataset contains some labelling mistakes.

Two-row plates (common on motorcycles, autos and trucks) do not need separate handling. The reader gets 27 of the 29 two-row test photos right as photographed and 20 of 29 at 20 px, against 208 of 242 and 135 of 242 for one-row plates.

The blurred versions use the same kind of damage as the training augmentation, so they show what the model has learned to undo rather than every way a real photo can be blurred. Plates under about 15 px tall are still mostly unreadable, and are flagged as uncertain.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/detection_dark.png">
  <img src="docs/images/detection_light.png" alt="Bar chart: on 882 unseen photos precision rises from 0.77 to 0.98 and recall from 0.84 to 0.99; on the Roboflow test split precision rises from 0.93 to 0.98 and recall stays at 0.87" width="720">
</picture></p>

**Plate detection** (a detection counts if it overlaps a real plate by IoU ≥ 0.5):

| Test photos | Shipped detector (precision / recall) | Previous detector: YOLOv8n, 245 photos |
| --- | --- | --- |
| 882 photos from the second dataset's test split | **0.98 / 0.99** | 0.77 / 0.84 |
| Roboflow test split, 35 photos, 45 plates | **0.98 / 0.87** | 0.93 / 0.87 |
| Roboflow test + valid, 129 plates | **0.97 / 0.90** | 0.90 / 0.87 |

Neither test split was used for training. The Roboflow valid split selected the best training epoch and the confidence cut-off. On the Roboflow test split the new detector makes 1 false detection where the previous one made 3, and all 23 readable plates are detected and read correctly (22 before).

Only 35 of the 882 photos are large enough to be scanned in tiles. On those, tiling finds 2 more labelled plates and adds 4 unmatched detections (precision 0.986 → 0.981, recall 0.983 → 0.986). On inspection, about half of the unmatched detections in these photos are real plates that the dataset did not label, such as distant cars. The rest are stickers, a light and police livery.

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

### Large photos and video

Tiling was measured with `--tiles` on 46 large frames (1888×1212), each a 4×4 mosaic of photos from the second dataset's test split, 736 plates in all:

| Detector on large frames | Precision | Recall | Time per frame (laptop CPU) |
| --- | --- | --- | --- |
| Whole frame only | 0.99 | 0.82 | 0.05 s |
| Plus 640 px tiles (app default) | **1.00** | **1.00** | 0.64 s |

For video, `video.py` follows each plate from frame to frame and combines its readings with a vote, character by character and weighted by confidence. Measured with `--video` on simulated video of the 271 held-out Indian plates: eight frames of each, every frame shrunk, shifted, blurred and compressed slightly differently.

| Plate height in the frames | One frame read right | Vote over 8 frames read right |
| --- | --- | --- |
| About 20 px | 54% | **66%** |
| About 16 px | 30% | **46%** |

**Known limits.** Small plates are the main weakness (see also the Indian results above): when benchmark plates are shrunk to half size, exact readings fall from 96% to about 60%, and super-resolution does not recover them. The second dataset is mostly Vietnamese plates plus Open Images photos, so the detection figures say less about other countries.

## Try it online

Open **<https://krishnasidhvi.github.io/Capstone_DATA606/>** ([Hindi](https://krishnasidhvi.github.io/Capstone_DATA606/?lang=hi)). Choose a photo (or the sample) and the page shows each plate's close-up, its reading and region, and the photo with the plates outlined. It is in English and Hindi: the **हिन्दी / English** link switches language, the choice is remembered, and browsers set to Hindi get Hindi automatically (or link to [`?lang=hi`](https://krishnasidhvi.github.io/Capstone_DATA606/?lang=hi)). It runs the app's detector, readers and Indian format rule in the browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/). The photo is never uploaded, and there is no server to run.

- **First visit**: about 41 MB of models download once. The browser keeps them, so later visits are ready in under a second.
- **Speed**: on a laptop, about 0.2 s per photo with WebGPU (Chrome, Edge, recent Safari) or 1–2 s on the CPU otherwise. Phones are slower.
- **Same results as the app**: the page runs the same code path, ported to JavaScript (`web/pipeline.js`). This was tested against the Python app on 140 photos and 400 plate boxes:

  | Check | Same as the app |
  | --- | --- |
  | Plates found | 171 of 171 (plus 1 extra low-confidence box) |
  | Reading of the plates found | 163 of 171; the others are uncertain readings in both |
  | Reading of 400 labelled boxes and Indian crops | 393 of 400, with the same accuracy (306 right in both) |
  | Uncertain flag | 399 of 400 boxes |

  The small differences come from resizing images slightly differently from OpenCV.
- **One set of translations**: the page's Hindi text lives in `i18n.py` with the app's, and `tests/test_web.py` checks that every text on the page has a translation.
- **Differences from the app**: on photos larger than 1920 px, plates are looked for in a 1920 px copy (to keep phones fast) and read from the full photo. The page has no vehicle type, video, API or traffic desk; use the app for those.

The page is published by `.github/workflows/pages.yml` on every push to main that changes it or the models. To try it locally:

```sh
pip install onnx onnxslim pyyaml     # plus requirements.txt
python web/build.py                  # exports the models to web/models/
python -m http.server -d web 8000    # then open http://localhost:8000
```

## Using the web app

To just try the reader, use the [online demo](https://krishnasidhvi.github.io/Capstone_DATA606/); nothing needs installing. Run the app yourself for the JSON API, video, vehicle types and the traffic desk:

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

The first request downloads the three plate-reading models and the vehicle-type model (about 20 MB in total, once). Later requests take well under a second on a laptop CPU; large photos scanned in tiles take about half a second longer. The Docker image already contains every model.

Each detected plate is shown as a card with its close-up, the reading, the guessed region, and the detection and OCR confidence. Confident readings are green. Uncertain ones are orange, end in `?` on the photo, list the other models' readings under "Could also be", and should be checked against the close-up. Cards also show the vehicle type when the plate is on a recognised vehicle.

The page works on phones: the upload button opens the camera or the gallery. The **हिन्दी / English** link in the header switches the language and is remembered for the session. Each address can upload 30 photos a minute (`RATE_LIMIT_PER_MINUTE`). Staff log in at `/desk`; see [Traffic desk](#traffic-desk).

### Reading Indian plates

The Indian plate reader is on by default, in the app and in the [online demo](https://krishnasidhvi.github.io/Capstone_DATA606/). It ships with the repo (`static/models/plate_reader_india.onnx`), so there is nothing extra to install. Upload a photo as usual. Every plate is first read by the Indian reader, and if that reading fits an Indian format (`MH 12 AB 1234`, `DL 3C AB 1234`, `22 BH 1234 AA`) it is used:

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

### Video and camera streams

```sh
python video.py dashcam.mp4 --every 2 --csv plates.csv --annotated outlined.mp4
python video.py rtsp://camera-address/stream --camera gate-1 --log    # log to the traffic desk
python video.py 0                                                      # first webcam
```

Each plate is printed once, when it leaves the picture, with how many frames it was seen in and how many of their readings agree with the final one. A plate is flagged uncertain if the readings agree less than half the time.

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

`box` is `[x1, y1, x2, y2]` in pixels of the uploaded image. `alternatives` lists different readings from the check models, and `region` is `null` when the reader is not sure of it. `vehicle` (not shown) is the vehicle type, or `null` when the plate is not on a recognised vehicle, as in close-ups. Errors return `{"error": "..."}` with status 400 (bad upload), 401 (wrong API key), 429 (too many requests) or 500 (missing model weights).

Cameras and other systems can log readings to the traffic desk. To do so, send an officer's API key (made on the desk's Users page) and a source name:

```sh
curl -H "X-API-Key: $KEY" -F source=gate-1 -F "input_img=@car.jpg" https://your-server/api/detect
```

Each plate in the response then also has a `reading_id` and an `alerts` list of watch-list matches.

## Traffic desk

The public page stores nothing. The traffic desk at `/desk` is for staff, and it keeps a log:

- **Log readings**: upload photos or video clips with a source name (a camera, a checkpoint). Cameras can also log through `video.py --log` or the API.
- **Search** by plate, with `*` and `?` wildcards (`KA01*`, `MH12??1234`), and by source, time and status. Export the results as CSV.
- **Dashboard**: readings per hour (or per day over 7 days), by state, by vehicle type and by source.
- **Review queue**: uncertain readings wait for a person to confirm, correct or reject them while looking at the plate close-up. Search finds corrected readings under their corrected number.
- **Watch-list**: plates on it raise an alert when read, including when a reviewer corrects a reading to a watched plate. Alerts show whether the reading was uncertain, and each alert is marked as checked.
- **Audit log** of every log-in, search, export, review, watch-list change and user change.

Create the first account from the command line, then add others on the Users page:

```sh
python storage.py add-user admin --role admin     # asks for a password (10+ characters)
SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))") gunicorn app:app
```

| Role | Can |
| --- | --- |
| `viewer` | Search, see the dashboard and alerts |
| `officer` | All of that, plus log readings, review, manage the watch-list, export CSV, use an API key |
| `admin` | All of that, plus add and disable users, make API keys and read the audit log |

Readings are stored in SQLite (`instance/plates.db`), together with a small close-up of each plate. Readings and alerts older than `RETENTION_DAYS` (30 by default) are deleted automatically. Run `python storage.py purge` to delete them now.

## Privacy and lawful use

Plate numbers, together with times and places, are personal data. In India they fall under the Digital Personal Data Protection Act, 2023. The app is built to collect as little as it can, but the organisation that deploys it decides what is lawful and must make sure it is.

- **The public page and the API without a key store nothing.** Photos are processed in memory. The server log records only how many plates were found, never the numbers.
- **The desk keeps data only for `RETENTION_DAYS`.** Set `STORE_CROPS=0` to keep no images at all. Every access is in the audit log. Sessions expire after 8 hours, cookies are HTTP-only and same-site, and every form is protected against cross-site request forgery.
- **A person checks before anyone acts.** The reader still makes mistakes, especially on small, blurred or unusual plates. Treat a reading or an alert as a lead to verify against the close-up and the vehicle, never as proof for a fine or a stop.
- **Vehicle owner lookups** (Vahan, e-Challan and similar government systems) are not built in. They are available only to authorised agencies, through the official access process of the Ministry of Road Transport and Highways and the National Informatics Centre. Do not scrape them.
- **Licences**: this project is under AGPL-3.0 (see [License](#license)), which requires publishing your source code if you offer a modified version as a network service. The YOLO detector it builds on is AGPL-3.0 too; Ultralytics sells a separate licence for closed-source use. The Indian training data was published without a licence (see [Datasets and models](#datasets-and-models)). Check both before public or commercial deployment.

## Deploying

### Docker with HTTPS

`deploy/docker-compose.yml` runs the app behind [Caddy](https://caddyserver.com), which gets and renews a Let's Encrypt certificate for your domain:

```sh
cp deploy/env.example deploy/.env      # set DOMAIN and SECRET_KEY
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build
docker compose -f deploy/docker-compose.yml exec app python storage.py add-user admin --role admin
```

The image (about 2.6 GB) downloads all models at build time, so it runs without internet access. This was checked by running it with networking switched off. It uses CPU-only PyTorch; to use a GPU, remove the PyTorch index URL from the `Dockerfile`. The database is kept in the `plate-data` volume. To run without Caddy: `docker build -t plate-reader . && docker run -p 8000:8000 -e SECRET_KEY=... -v plate-data:/app/instance plate-reader`.

### Faster detection on GPUs and edge devices

```sh
python export_models.py                       # ONNX
python export_models.py --format openvino     # Intel CPUs and integrated GPUs (pip install openvino)
python export_models.py --format engine --half --device 0   # NVIDIA TensorRT, e.g. on a Jetson
PLATE_MODEL_PATH=static/models/exported/plate_detector.onnx gunicorn app:app
```

The script exports the detector to `static/models/exported/`. It then times the export against the PyTorch model on the 35 Roboflow test photos and checks that both find the same plates. On an Apple M5 CPU:

| Detector | Time per photo | Same boxes as PyTorch |
| --- | --- | --- |
| PyTorch (default) | 48–50 ms | |
| ONNX Runtime | 38 ms (1.3× faster) | 123/123 |
| OpenVINO | 31 ms (1.6× faster) | 123/123 |

The plate readers are already ONNX models.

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
| `TILE_SIZE` | `640` | Tile size for scanning large photos; `0` to scan the whole photo only |
| `VEHICLE_TYPE_MODEL` | `static/models/yolo26n.pt` | COCO model for vehicle types (downloaded on first use); empty to disable |
| `MAX_UPLOAD_MB` | `64` | Largest upload (videos on the desk) |
| `RATE_LIMIT_PER_MINUTE` | `30` | Uploads per minute per client address on the public page and keyless API; `0` for no limit |
| `DATABASE_PATH` | `instance/plates.db` | Traffic-desk database |
| `RETENTION_DAYS` | `30` | Readings older than this are deleted; `0` keeps them forever |
| `STORE_CROPS` | `1` | `0` keeps no plate images in the desk log |
| `VIDEO_MAX_FRAMES` | `900` | Frames read per video uploaded on the desk |
| `SESSION_COOKIE_SECURE` | `0` | `1` when served over HTTPS (set by the Docker setup) |
| `TRUST_PROXY` | `0` | `1` only behind a reverse proxy, to take the client address from it (set by the Docker setup) |
| `PORT` | `5000` | Development server only |
| `SECRET_KEY` | development placeholder | **Must** be set to a long random value in production; it signs the desk's log-in sessions |

## Evaluating and re-training

```sh
python evaluate.py                 # Roboflow test split; --split valid|all, --ocr-engine easyocr|tesseract
python evaluate.py --independent   # also the second dataset: 50 labelled plates and 882 photos
python evaluate.py --india         # also 132 held-out Indian plates, sharp and blurred (needs pyarrow)
python evaluate.py --tiles         # also detection on large frames, with and without tiles
python evaluate.py --video         # also the multi-frame vote on simulated video of the Indian plates
python export_models.py            # export the detector and compare speed and boxes with PyTorch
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

GitHub Actions runs the tests on Python 3.10, 3.11 and 3.12 for every push and pull request (`.github/workflows/tests.yml`); the **Tests** badge at the top shows the latest result on `main`. The **coverage** badge shows the share of code the tests run; see [Test coverage](#test-coverage). The **mutation score** badge shows the share of deliberate mistakes the tests catch; see [Mutation testing](#mutation-testing).

Most tests use a fake detector, covering upload errors, the optional vehicle filter, the confidence cut-off, uncertain flags and the JSON API. `tests/test_desk.py` covers the desk: storage, wildcard search, retention, watch-list alerts, review, log-in, roles, forgery protection, rate limits, API keys and Hindi. `tests/test_desk_routes.py` goes through the desk's pages one by one: safe redirects after log-in, the warning about the placeholder `SECRET_KEY`, log-out, missing and unreadable uploads, video uploads (and that the temporary copy is deleted), crops, review, the watch-list and alerts, enabling and disabling users, refused new users and the audit page. `tests/test_storage.py` tests `storage.py` on its own: crop shrinking, retention (including turning it off), search by time and review status, the dashboard counts by hour and by day, watch-list updates, API keys of disabled users, the audit trail and the `storage.py` command line. `tests/test_app_paths.py` reaches the rest of `app.py`: the EasyOCR and Tesseract readers with stand-in modules (so they run without either installed), how the Indian, main and check readers' results are combined, the old misspelled weights path, boxes outside the image, the rate-limit window, error answers, shrinking large result images, running behind a proxy (`TRUST_PROXY`) and starting the server with `python app.py`. `tests/test_app_exact.py` pins down `app.py`'s exact behaviour, written for the changes that survived mutation testing: plate and vehicle box edges, which tiles are scanned and which boxes a tile edge cuts, how duplicate boxes are merged, the settings passed to each model, rounding, the image clean-up before Tesseract, and the annotated image pixel for pixel. `tests/test_video_tiles.py` covers the video vote and tracker, tiling and vehicle types, and `tests/test_video.py` runs `video.py` end to end on generated videos: tracking, voting, the annotated output and the command line with CSV and desk logging, including `python video.py` itself. The training and evaluation scripts are tested without downloading datasets or training real models: `tests/test_evaluate.py` runs every `evaluate.py` report on tiny generated datasets with a stand-in detector and reader, so the printed figures can be checked by hand; `tests/test_train_detector_export.py` uses a stand-in for Ultralytics' YOLO to check the downloads, the merged training set (group caps and pseudo-labelled vehicles), training and the export comparison; `tests/test_plate_synth.py` checks the synthetic plates and degradations, and `tests/test_plate_synth_exact.py` checks every random choice they make and the images that result, pixel for pixel, with a stand-in random generator that answers at the ends of each range; and `tests/test_train_reader.py` checks the Indian data splits (no plate in two splits), the replay crops, a short real training run of a tiny stand-in model, and the real fast-plate-ocr model converted to PyTorch with its trained weights written back into ONNX. `tests/test_web_build.py` builds the demo's files into a fake repository (float16 weights cast back to float32 inside the model, the readers' settings, the version hash the page uses to re-download, the shared district rule and the Hindi text), and `tests/test_make_figures.py` draws every README chart in both themes and checks its headline labels against the README's own figures. `test_real_model_finds_and_reads_plate` runs the shipped detector and plate reader on `tests/data/car.jpg` and expects `FAG643`. `tests/test_plate_formats.py` checks the plate-format rule, and two tests check that drawn Indian plates go to the Indian reader. The EasyOCR and Tesseract tests on real images are skipped if those are not installed.

### Test coverage

The tests run every line of every Python file in the repository (1,828 lines) and take both directions of every `if` and loop (522 branches): 100% of each. Only the tests themselves are not counted (`.coveragerc`). CI measures this on Python 3.12 for every push to `main` and publishes the figure for the **coverage** badge.

| File | What it is | Lines | Lines run | Branches run | Tests |
|---|---|---:|---:|---:|---|
| `app.py` | Detection, reading, web page and JSON API | 337 | 100% | 100% | `test_app.py`, `test_app_paths.py`, `test_app_exact.py` |
| `desk.py` | Traffic desk pages | 177 | 100% | 100% | `test_desk.py`, `test_desk_routes.py` |
| `storage.py` | Reading log, users, watch-list, audit trail | 183 | 100% | 100% | `test_storage.py`, `test_desk.py` |
| `video.py` | Video files, webcams and streams | 129 | 100% | 100% | `test_video.py`, `test_video_tiles.py` |
| `plate_formats.py` | Indian plate format rule | 67 | 100% | 100% | `test_plate_formats.py` |
| `config.py`, `i18n.py` | Settings and Hindi text | 31 | 100% | 100% | all of the above, `test_web.py` |
| `evaluate.py` | Accuracy reports | 235 | 100% | 100% | `test_evaluate.py` |
| `train_plate_detector.py` | Detector training | 96 | 100% | 100% | `test_train_detector_export.py` |
| `export_models.py` | Detector export | 58 | 100% | 100% | `test_train_detector_export.py` |
| `train_plate_reader.py` | Indian reader training | 251 | 100% | 100% | `test_train_reader.py` |
| `plate_synth.py` | Synthetic plates and blur | 103 | 100% | 100% | `test_plate_synth.py`, `test_plate_synth_exact.py` |
| `web/build.py` | Builds the browser demo's models | 64 | 100% | 100% | `test_web_build.py` |
| `docs/make_figures.py` | Draws the README charts | 97 | 100% | 100% | `test_make_figures.py` |
| **Total** | | **1,828** | **100%** | **100%** | 306 tests |

To see it yourself:

```sh
pytest --cov --cov-report=term-missing   # lines and branches run, per file, with anything missed
pytest --cov --cov-report=html           # browsable report in htmlcov/
```

**What 100% does and does not mean.**

- **Branches.** Branches are counted as well as lines, so a test that only ever takes one side of an `if` leaves the figure below 100%.
- **Checked against deliberate mistakes.** A line that runs is not necessarily checked. While writing these tests, every file in the table except `config.py`, `i18n.py` and `plate_formats.py` was broken on purpose by hand (77 small changes in all, such as skipping a check or swapping a value) to confirm a test fails. Every change was caught, after a few tests were strengthened. CI now does the same automatically, with thousands of changes: see [Mutation testing](#mutation-testing).
- **Stand-ins.** Most tests replace the detector, the plate readers, downloads and training with small stand-ins, so they run in seconds without a GPU. The real models are run by a few tests in `test_app.py` (the shipped detector and plate readers on a real photo and on drawn Indian plates) and by the plate reader conversion and export tests in `test_train_reader.py`. How accurate the models are is measured by `evaluate.py` (see [Results](#results)), not by the tests.
- **Optional tools.** Some tests need tools that are not in `requirements.txt` and are skipped without them:
  - `onnx`, `onnxslim` and `onnx2torch` for the plate reader export and the demo build (CI installs them);
  - `easyocr` and `tesseract` for reading real images with those engines (CI does not install them, so 2 tests are skipped there).

  Coverage stays at 100% without EasyOCR and Tesseract because `test_app_paths.py` covers their code with stand-ins.

When you change the code, add tests that keep every line and branch running. CI prints the per-file figures in its log for every push and pull request.

### Mutation testing

Coverage shows which code the tests run, not whether they would notice if it were wrong. Mutation testing checks that: [mutmut](https://github.com/boxed/mutmut) makes thousands of small changes to the code, one at a time (flipping a comparison, changing a number, replacing a string, dropping an argument), and runs the tests that reach each change. A change that makes a test fail, or makes the tests run far longer than usual (an endless loop, for example), is **caught**; one the tests do not notice **survived**. The mutation score is the share caught.

CI runs it on every push to `main` (`.github/workflows/mutation.yml`, settings in `setup.cfg`); it takes about an hour, so it does not run on pull requests. The score is **only reported**, in the **mutation score** badge and in each run's summary, which has a table per file and the list of changes that survived. A low score does not fail the build.

The latest full run in CI (December 2026) caught 5,432 of 6,264 changes: **86.7%**.

| File | Changes | Caught | Score |
|---|---:|---:|---:|
| `plate_formats.py` | 234 | 232 | 99.1% |
| `plate_synth.py` | 913 | 894 | 97.9% |
| `app.py` | 1,004 | 981 | 97.7% |
| `train_plate_detector.py` | 388 | 347 | 89.4% |
| `evaluate.py` | 1,045 | 923 | 88.3% |
| `video.py` | 522 | 426 | 81.6% |
| `desk.py` | 116 | 94 | 81.0% |
| `export_models.py` | 322 | 248 | 77.0% |
| `train_plate_reader.py` | 1,042 | 794 | 76.2% |
| `i18n.py` | 8 | 6 | 75.0% |
| `storage.py` | 670 | 487 | 72.7% |
| **Total** | **6,264** | **5,432** | **86.7%** |

`app.py` (73.5% in the first run) and `plate_synth.py` (60.7%) have tests written for their survivors: `tests/test_app_exact.py` and `tests/test_plate_synth_exact.py`. Almost none of the changes left in them alter what the code does (an argument set to the value it already defaults to, or a colour Pillow would clamp to 0-255 anyway). One depends on the platform: drawing text half a pixel to the right changes the image on ARM but not on GitHub's x86 runners.

`plate_formats.py`'s score moves between runs: 39 of its changes make its tests run close to the time limit, so they count as caught in some runs and as survivors in others. That moves the total by up to 0.6 points between runs of the same code.

`config.py` holds only settings, so mutmut finds nothing to change in it. `web/build.py` and `docs/make_figures.py` are left out because their tests run them as scripts, which mutmut cannot trace back to a test.

Not every survivor is a gap in the tests. Some changes make no difference to what the code does: `argmax(-1)` changed to `argmax(+1)` on a two-dimensional array (the same axis), a reworded `--help` text, or the detector told to print progress. Others were real gaps: changing `and` to `or` in the check that a plate's centre lies inside a vehicle's box (`vehicle_types` in `app.py`) survived the first run, because no test had a plate whose centre is within the vehicle's width but not its height; `test_app_exact.py` now has one. The list in the CI summary is a place to look for tests worth adding, not a list of bugs.

A change counts as caught by timing out only if its tests run more than 5 times as long as usual plus 10 seconds (`setup.cfg`). With mutmut's default allowance of 1 second, tests that take milliseconds were cut off on GitHub's runners and wrongly counted as caught.

To run it yourself (about an hour on 4 cores). Use Linux, as CI does: on macOS, test processes that mutmut starts after OpenCV, PyTorch or ONNX Runtime are loaded crash. In Docker on a Mac, some hang and are wrongly counted as timeouts, which raised the score by about 6 points in a trial run.

```sh
pip install mutmut==3.10.0
mutmut run                       # results are kept in mutants/
mutmut results                   # the changes that survived
mutmut show <name>               # the change itself, as a diff
```

## Repository layout

| Path | What it is |
| --- | --- |
| `app.py`, `config.py`, `templates/` | Flask web app and JSON API |
| `desk.py`, `storage.py`, `templates/desk/` | Traffic desk and its SQLite storage (`python storage.py add-user` / `purge`) |
| `video.py` | Reads plates from video files, webcams and streams |
| `i18n.py` | Hindi interface text, for the app and the online demo |
| `Dockerfile`, `deploy/` | Container image, and Docker Compose with Caddy for HTTPS |
| `export_models.py` | Exports the detector to ONNX, OpenVINO, TensorRT and other formats |
| `web/`, `.github/workflows/pages.yml` | The in-browser demo page (`pipeline.js` is the JavaScript port of the pipeline), its model build script, and the workflow that publishes it |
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
| `train/`, `train2/` | Plots from the notebook training runs (plate detector, character detector) |
| `data.yaml` | Dataset config of the notebook's character detector |

The notebook's character detector (66 classes, `train2/`) reaches mAP50 0.31 after 20 epochs, which is too weak for reading plates, so the app uses a dedicated plate reader instead.

## Further improvements

- **Real Indian photos with known plate numbers**, under a clear licence, from the cameras the app would run on (day, night, rain, two-row and commercial plates). They are needed to measure real-world accuracy and to train on real blur instead of simulated blur. No suitable openly licensed set was found: the one CC BY 4.0 Indian plate dataset on Hugging Face holds no images.
- **Small plates in single photos**: tiling helps when the photo has the pixels. Below about 15 px of plate height, only more frames (video) or a better camera help.
- **Format rules for more countries**, using the predicted region to settle `O`/`0`-style confusions.
- **Translations into more Indian languages** (add a dictionary to `i18n.py`).
- **A benchmark from more countries**, with photos known to be outside the plate reader's training data.

## Datasets and models

- License Plates (Roboflow, `samrat-sahoo/license-plates-f8vsn` v3, CC BY 4.0): 245 train, 70 valid and 35 test images; classes `license-plate` and `vehicle`.
- License Plate Object Detection (Hugging Face, `keremberke/license-plate-object-detection`, CC BY 4.0): 6,176 train, 1,765 valid and 882 test images; plates only.
- Indian Number Plate (Hugging Face, `zenitsu09/indian-number-plate`): 1,709 plate crops with plate text, used to fine-tune and test the Indian plate reader. **No licence is stated on the dataset page**; check its terms before redistributing the fine-tuned reader.
- Character detection, used by the notebooks: <https://universe.roboflow.com/alphabettraining/character-detection-iis85/dataset/2> (CC BY 4.0)
- Plate reader: fast-plate-ocr (MIT licence); the Indian reader is fine-tuned from its `cct-s-v2-global-model`. Detector: Ultralytics YOLO26 (AGPL-3.0); vehicle types: the COCO-pretrained YOLO26n (AGPL-3.0).

## Contributing

Bug reports, fixes, translations and improvements are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up, test and measure a change.

## Citing

To cite this project, use GitHub's **Cite this repository** button (on the right of the repository page), which gives APA and BibTeX from [CITATION.cff](CITATION.cff). Please also credit the datasets and models it builds on (see [Datasets and models](#datasets-and-models)).

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). It matches the licence of the Ultralytics YOLO detector it is built on. You may use, change and share the code and the trained models. If you share a changed version, or run one as a service that other people use over a network, you must make its full source code available under the same licence.

Parts that come from elsewhere keep their own terms:

- **fast-plate-ocr** plate readers (downloaded on first use, and the base of `static/models/plate_reader_india.onnx`): MIT licence.
- **Roboflow and Hugging Face plate datasets** used for training and evaluation: CC BY 4.0, which requires crediting them (see [Datasets and models](#datasets-and-models)).
- **The Indian plate dataset** behind the fine-tuned Indian reader states no licence. Using or sharing that reader may need its author's permission; this repository's licence cannot grant rights its authors do not have.
