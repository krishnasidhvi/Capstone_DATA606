"""plate_synth.py: synthetic Indian plates and the degradations used to train the plate reader."""
import random

import cv2
import numpy as np
import pytest

import plate_synth
from plate_formats import INDIAN_PATTERN, INDIAN_STATE_CODES


def test_random_plates_are_valid_indian_numbers():
    rng = plate_synth.seeded(0)
    plates = [plate_synth.random_plate(rng) for _ in range(2000)]
    assert all(INDIAN_PATTERN.match(p) and len(p) <= 10 for p in plates)
    bharat = [p for p in plates if p[2:4] == 'BH']
    assert 40 < len(bharat) < 200                                   # about 5%
    assert {p[:2] for p in plates if p not in bharat} <= set(INDIAN_STATE_CODES)
    assert len({p[:2] for p in plates}) > 20                       # many states
    lengths = {len(p) for p in plates}
    assert {7, 8, 9, 10} <= lengths                                # district and series lengths vary
    # the same seed gives the same plates
    assert [plate_synth.random_plate(plate_synth.seeded(5)) for _ in range(3)] == \
        [plate_synth.random_plate(plate_synth.seeded(5)) for _ in range(3)]


@pytest.mark.parametrize('text, groups', [
    ('KA01AB1234', ['KA', '01', 'AB', '1234']),
    ('DL3CAB1234', ['DL', '3', 'CAB', '1234']),
    ('MH121234', ['MH', '12', '1234']),                            # no series letters
    ('22BH1234AA', ['22', 'BH', '1234', 'AA']),
])
def test_plates_split_into_their_printed_groups(text, groups):
    assert plate_synth._groups(text) == groups


def test_fonts_are_required(monkeypatch, tmp_path):
    font = tmp_path / 'Bold.ttf'
    font.write_bytes(b'')
    monkeypatch.setattr(plate_synth, 'FONT_FILES', [str(tmp_path / 'missing.ttf'), str(font)])
    assert plate_synth.fonts() == [str(font)]
    monkeypatch.setattr(plate_synth, 'FONT_FILES', [str(tmp_path / 'missing.ttf')])
    with pytest.raises(FileNotFoundError, match='FONT_FILES'):
        plate_synth.fonts()


@pytest.fixture(scope='module')
def font_files():
    try:
        return plate_synth.fonts()
    except FileNotFoundError:
        pytest.skip('no bold sans font on this machine')


def test_render_draws_plates_of_every_style(font_files):
    images = [plate_synth.render(plate_synth.random_plate(rng), rng, font_files)
              for rng in (random.Random(seed) for seed in range(40))]
    for a in images:
        assert a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3
        assert a.shape[1] > a.shape[0] > 20
        assert a.std() > 10                                         # something is drawn
    # one-row plates are much wider than tall; two-row plates (about 12%) are squarer
    ratios = [a.shape[1] / a.shape[0] for a in images]
    assert max(ratios) > 3 and min(ratios) < 2.2
    # the same seed draws the same plate
    again = plate_synth.render(plate_synth.random_plate(random.Random(3)), random.Random(3), font_files)
    first = plate_synth.render(plate_synth.random_plate(random.Random(3)), random.Random(3), font_files)
    assert np.array_equal(again, first)


def test_jitter_moves_each_edge_a_little():
    a = np.arange(100 * 400 * 3, dtype=np.uint32).reshape(100, 400, 3).astype(np.uint8)
    for seed in range(200):
        out = plate_synth.jitter(a, random.Random(seed))
        h, w = out.shape[:2]
        assert 100 - 12 <= h <= 100 + 24 and 400 - 32 <= w <= 400 + 64


def test_degrade_keeps_a_valid_image_and_is_milder_at_low_strength():
    plate = np.full((80, 320, 3), 255, np.uint8)
    for x in range(40, 280, 30):
        plate[20:60, x:x + 12] = 0                                  # dark strokes, like characters
    original = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(float).ravel()

    def damage(strength, seed):
        out = plate_synth.degrade(plate, random.Random(seed), strength)
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
        return out

    def likeness(strength):
        # correlation with the original ignores the random brightness and contrast changes
        return np.mean([np.corrcoef(original, cv2.cvtColor(cv2.resize(damage(strength, s), (320, 80)),
                                                           cv2.COLOR_BGR2GRAY).astype(float).ravel())[0, 1]
                        for s in range(100)])

    heights = {damage(1.0, s).shape[0] for s in range(60)}
    assert 80 in heights and len(heights) > 10                      # sometimes untouched, mostly resized
    mild, full = likeness(0.35), likeness(1.0)
    assert mild > 0.95 and full < mild - 0.03                       # 0.98 and 0.93 when written
    assert np.array_equal(damage(0.5, 9), damage(0.5, 9))           # reproducible


def test_blur_like_zoom_shrinks_then_scales_up_four_times():
    plate = np.full((60, 240, 3), 200, np.uint8)
    out = plate_synth.blur_like_zoom(plate, 20)
    assert out.shape == (80, 320, 3)
    assert plate_synth.blur_like_zoom(np.full((60, 12, 3), 200, np.uint8), 14).shape == (56, 32, 3)   # at least 8 px wide
