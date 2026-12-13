# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Accuracy figures come from `evaluate.py` on data held out of training (see [Results](README.md#results)).

## [Unreleased]

### Added

- `CHANGELOG.md`.
- Tests for `video.py` (`tests/test_video.py`), and a CI coverage badge: test coverage of the app is 87% (`video.py` 54% → 99%).
- Tests for the desk's pages (`tests/test_desk_routes.py`): `desk.py` 80% → 100%, the app as a whole 87% → 92%.
- Tests for `storage.py` (`tests/test_storage.py`): `storage.py` 87% → 100%, the app as a whole 92% → 95%.
- Tests for the rest of `app.py` (`tests/test_app_paths.py`): `app.py` 86% → 100%, the app as a whole 95% → 99%.
- A test that runs `python video.py` as a program: `video.py` 99% → 100%, so every file of the app is now fully covered.
- Tests for the training, evaluation and export scripts (`tests/test_evaluate.py`, `tests/test_train_detector_export.py`, `tests/test_plate_synth.py`, `tests/test_train_reader.py`), with stand-ins for the downloads and for YOLO. They are now counted in the coverage badge, which stays at 100%. CI installs `onnx`, `onnxslim` and `onnx2torch` so the plate reader's export is tested on the real model.
- Tests for `web/build.py` (`tests/test_web_build.py`) and `docs/make_figures.py` (`tests/test_make_figures.py`). Every Python file in the repository is now counted in the coverage badge, at 100%.
- A [Test coverage](README.md#test-coverage) section in the README: coverage per file, how to measure it, and what 100% does and does not mean.
- Tests that open the desk's log-in, home, search and users pages, draw a plate with no reading, and train until the data runs out. Branch coverage is now 100% too, and the coverage badge counts branches as well as lines.
- Mutation testing in CI with [mutmut](https://github.com/boxed/mutmut) (`.github/workflows/mutation.yml`, settings in `setup.cfg`): on every push to `main`, thousands of small changes are made to the code and the share the tests catch is reported in the run's summary and a new **mutation score** badge. It is reported only and does not fail the build. The latest run caught 86.7% (5,432 of 6,264). See [Mutation testing](README.md#mutation-testing).
- Tests for the changes to `app.py` that survived mutation testing (`tests/test_app_exact.py`, 84 tests): box and tile edges, merging duplicate boxes, model settings, rounding, the Tesseract clean-up and the annotated image pixel for pixel.
- Tests for the changes to `plate_synth.py` that survived mutation testing (`tests/test_plate_synth_exact.py`, 26 tests): every random choice the synthetic plates and degradations make, and the resulting images pixel for pixel.

### Removed

- Unused files from the original starter template: `fabfile.py` (a Fabric 1 script for tests that do not exist), `forms.py` and `models.py` (forms and a database setup nothing used), `Procfile.dev`, and the `sqlalchemy` dependency they needed.
- `yolov8n.pt`, the stock weights the 2023 notebooks start from; Ultralytics downloads them when needed.
- `validated images/`, whose plots duplicate `train/`.

### Fixed

- `export_models.py --int8` calibrated the plate detector on the notebook's character dataset; it now uses the plate dataset.
- `evaluate.py` stopped with a division by zero when none of the photos in `--data-dir` had plates with text labels in `benchmark/plate_text.json`; it now reports detection and says OCR was not measured.

## [1.0] - 2026-12-13

The first release. **[Try it in your browser](https://krishnasidhvi.github.io/Capstone_DATA606/)**.

### Added

- **Plate reading** with [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), a reader trained only on licence plates that also reports the plate's country or region.
  - Two more reader models double-check each reading. When they disagree, or a character is unsure, the reading is flagged uncertain and the alternatives are shown.
- **Indian plates**:
  - a format rule (`plate_formats.py`) that forces readings that look Indian into a valid layout, fixing letter/digit mix-ups;
  - the rule knows every state code, including Telangana's `TG`, and the district numbers in use in each state, and covers the Bharat (`BH`) series;
  - a reader fine-tuned on Indian and blurry plates (`static/models/plate_reader_india.onnx`, trained with `train_plate_reader.py` and `plate_synth.py`).
- **Tiled detection** of large photos at full resolution, so distant plates are found: recall on large frames 0.82 → 1.00.
- **Video** (`video.py`): files, webcams and RTSP streams. Each plate is followed across frames and its readings are combined by a vote: blurred 20 px plates go from 54% right in one frame to 66% over eight.
- **Vehicle type** (car, motorcycle, bus, truck, bicycle) for each plate.
- **Traffic desk** (`/desk`), a logged-in area for staff:
  - logging photos and videos, then searching with wildcards and exporting to CSV;
  - a dashboard;
  - a review queue for uncertain readings;
  - watch-list alerts;
  - viewer, officer and admin roles, and an audit log.
- **JSON API** (`/api/detect`), with optional logging to the desk using an officer's API key.
- **Privacy and security**:
  - the public page stores nothing, and server logs contain no plate numbers;
  - desk readings are deleted after `RETENTION_DAYS` (30 by default);
  - forms are protected against forgery, and uploads are rate limited;
  - session cookies are HTTP-only and same-site, and API keys are stored only as hashes.
- **Hindi interface** for the app and the online demo, from one dictionary (`i18n.py`).
- **Deployment**: a `Dockerfile` whose image runs without internet access, and `deploy/` with Docker Compose and Caddy for automatic HTTPS.
- **`export_models.py`**, which exports the detector to ONNX (1.3× faster on CPU), OpenVINO (1.6×), TensorRT and other formats, and checks that the export finds the same boxes.
- **Online demo** on GitHub Pages (`web/`): the pipeline ported to JavaScript and run in the browser with ONNX Runtime Web. Photos never leave the device. It matches the app on 393 of 400 test plates; the rest are uncertain readings in both.
- **Evaluation**: `evaluate.py` with `--independent` (a second dataset, with 50 newly labelled plates), `--india`, `--tiles` and `--video`. Also two hand-labelled benchmarks in `benchmark/`, and a test suite (57 tests).
- **Project files**: AGPL-3.0 licence, contributing guide, code of conduct, security policy, issue and pull request templates, and a citation file.

### Changed

- **Detector**: retrained as YOLO26s on 3,369 photos from two datasets, replacing the notebook's YOLOv8n. Precision/recall on 882 unseen photos: 0.77/0.84 → 0.98/0.99.
- **Default reader**: fast-plate-ocr replaces EasyOCR, which is still available with `OCR_ENGINE=easyocr`. Plates read exactly right on the 74-plate benchmark: 26% → 96%. Indian plates as photographed: 28% → 87%.
- **On-vehicle filter**: now off by default (`REQUIRE_VEHICLE=1` turns it on), because with the new detector it removed no false detections.

### Fixed

- **The web app now runs end to end**:
  - added the missing `config.py` and templates;
  - replaced Windows-only paths;
  - the model is now loaded once;
  - fixed duplicate plate crops, GPU tensor conversion, a crash on images that needed padding, and unhandled bad uploads.
- **Notebooks**:
  - the character dataset is extracted to its own folder;
  - characters are read left to right;
  - fixed image resizing and tensor indexing.

## Before 1.0 (February to May 2023)

The original capstone work, in Colab notebooks:

- `number_plate_detection.ipynb`: data loading and a YOLOv8 plate detector.
- `number_plate_detection_phase2.ipynb`: plate cropping, contour segmentation and a first character model.
- `number_plate_detection_Final.ipynb`: the plate detector combined with a YOLO character detector (mAP50 0.31 after 20 epochs).
- A Flask app skeleton and the final presentation.

[Unreleased]: https://github.com/krishnasidhvi/Capstone_DATA606/compare/v1.0...HEAD
[1.0]: https://github.com/krishnasidhvi/Capstone_DATA606/releases/tag/v1.0
