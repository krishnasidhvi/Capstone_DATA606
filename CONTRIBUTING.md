# Contributing

Thanks for helping improve the number plate reader. Bug reports, fixes, better translations, test photos you have the rights to, and new features are all welcome.

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/krishnasidhvi/Capstone_DATA606/issues). For a wrong or missing reading, include:

- what you expected the plate to read and what the app or the [online demo](https://krishnasidhvi.github.io/Capstone_DATA606/) showed;
- where it happened (app, API, video, desk or online demo), and your browser for the demo;
- the photo, **only if** it is yours to share. Plate numbers are personal data: crop or blur anything you may not publish, and never post photos of other people's vehicles that identify them without their consent. A description and the plate's size in pixels usually help as much.

Please do not report security problems in public issues. Report them privately with the **Report a vulnerability** button on the [Security tab](https://github.com/krishnasidhvi/Capstone_DATA606/security); only the maintainers can see the report. See [SECURITY.md](SECURITY.md) for what is in scope.

## Setting up

```sh
git clone https://github.com/krishnasidhvi/Capstone_DATA606.git
cd Capstone_DATA606
python -m venv .venv && source .venv/bin/activate     # Python 3.10–3.12
pip install -r requirements.txt
pytest                                                 # should pass before you change anything
python app.py                                          # http://localhost:5000 (PORT=5001 on macOS)
```

The first run downloads the plate-reading models (about 20 MB). Training and some evaluations need extra packages, listed in `requirements.txt` and in [Evaluating and re-training](README.md#evaluating-and-re-training).

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep each pull request to one change, and add or update tests for it (`tests/`). Most tests use a fake detector, so they run in a few seconds without a GPU.
3. Run `pytest`. Every test must pass; tests that need EasyOCR or Tesseract are skipped if those are not installed.
4. Update the README when you change what the app does, its settings or its results, and add a line under **Unreleased** in [CHANGELOG.md](CHANGELOG.md).
5. Open a pull request against `main` that says what changed, why, and how you checked it.

### Changes that affect accuracy

Any change to the models, the plate-format rule (`plate_formats.py`), image handling or thresholds needs before-and-after numbers from [`evaluate.py`](README.md#evaluating-and-re-training), on the same splits:

```sh
python evaluate.py --independent --india    # add --tiles or --video for those features
```

Paste both outputs in the pull request. A change that helps one set of plates and hurts another (for example Indian plates against the 50-plate set) needs to say so. The README reports results that have been measured, including ideas that did not help; if your change does not improve the numbers, it can still be useful to record why.

### The online demo

The demo (`web/`) runs the same pipeline in the browser. `web/pipeline.js` is a JavaScript port of `app.py` and `plate_formats.py`, so a change to how plates are detected or read usually needs the same change in both. To try the demo locally:

```sh
pip install onnx onnxslim pyyaml
python web/build.py                   # exports the models to web/models/
python -m http.server -d web 8000     # then open http://localhost:8000
```

It is published to GitHub Pages automatically when `main` changes.

### Translations

All Hindi text, for the app and the demo, is in `i18n.py`, keyed by the English. To change wording or add text, edit the dictionary there; `tests/test_web.py` fails if any text on the demo page has no Hindi. Fixes from native speakers are especially welcome. To add another language, add a dictionary to `LANGUAGES` in `i18n.py`.

## Data and models

- Do not commit datasets; they are downloaded to `datasets/` and ignored by git. New datasets need a licence that allows training and redistribution of the resulting models, stated in the pull request and added to [Datasets and models](README.md#datasets-and-models).
- Commit new model weights only when they replace a shipped model, together with the evaluation results that justify the change and the command that trained them.
- Never commit secrets, a filled-in `deploy/.env`, a desk database (`instance/`), or photos you do not have the rights to.

## Code style

- Follow the style of the surrounding code: standard Python formatting (PEP 8), short functions with docstrings that say what they return, and comments that explain *why* rather than *what*.
- User-facing text goes through `_()` in templates so it can be translated.
- Keep new dependencies to a minimum and add them to `requirements.txt`.

## Licence

This project is licensed under [AGPL-3.0](LICENSE). By submitting a contribution, you agree that it is licensed under the same terms, and that you have the right to submit it.
