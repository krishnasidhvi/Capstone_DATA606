"""Exact behaviour of plate_synth.py: every random choice it makes (each range and list it draws
from) and the images it makes from them, pixel for pixel. A stand-in random generator answers
every call with the bottom or the top of its range and records the call, so each choice is
checked. Written for the changes mutation testing (mutmut) made that test_plate_synth.py's
broader checks let through: a range moved by one, a colour changed, a step of the degradation
dropped or reordered."""
import os

import cv2
import matplotlib
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import plate_synth
from plate_formats import INDIAN_STATE_CODES

FONTS = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf')
# Two different bold fonts that come with matplotlib, so the drawing is the same on every machine.
FONT_FILES = [os.path.join(FONTS, 'DejaVuSans-Bold.ttf'), os.path.join(FONTS, 'DejaVuSansMono-Bold.ttf')]


class Script:
    """Stands in for random.Random. randint, uniform and choice answer with the bottom of the range
    or the first item ('low'), or the top and the last item ('high'); random() answers from
    `randoms` while it lasts, then 0.0 or just under 1. `answers` overrides a call: {('randint',
    8, 22): 9} answers 9 to randint(8, 22). Every call is recorded in `calls`."""

    def __init__(self, end, randoms=(), uniforms=(), answers=None):
        self.end, self.randoms, self.uniforms, self.calls = end, list(randoms), list(uniforms), []
        self.answers = answers or {}

    def random(self):
        self.calls.append(('random',))
        return self.randoms.pop(0) if self.randoms else (0.0 if self.end == 'low' else 0.999999)

    def randint(self, a, b):
        self.calls.append(('randint', a, b))
        return self.answers.get(self.calls[-1], a if self.end == 'low' else b)

    def uniform(self, a, b):
        self.calls.append(('uniform', a, b))
        if self.uniforms:
            return self.uniforms.pop(0)
        return a if self.end == 'low' else b

    def choice(self, seq):
        self.calls.append(('choice', seq if isinstance(seq, str) else tuple(seq)))
        return self.answers.get(self.calls[-1], seq[0] if self.end == 'low' else seq[-1])


def jpeg(a, quality):
    ok, buf = cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def noise_image(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), np.uint8)


# --- fonts and plate numbers --------------------------------------------------------------------

def test_missing_fonts_message(monkeypatch, tmp_path):
    monkeypatch.setattr(plate_synth, 'FONT_FILES', [str(tmp_path / 'missing.ttf')])
    with pytest.raises(FileNotFoundError) as error:
        plate_synth.fonts()
    assert str(error.value) == 'No bold sans font found for synthetic plates; edit FONT_FILES in plate_synth.py.'


def test_bharat_series_plate_choices():
    rng = Script('low')
    assert plate_synth.random_plate(rng) == '21BH0000A'
    assert rng.calls == [('random',), ('randint', 21, 26), ('randint', 0, 9999), ('choice', (1, 2)),
                         ('choice', plate_synth.LETTERS)]
    rng = Script('high', randoms=[0.049])
    assert plate_synth.random_plate(rng) == '26BH9999ZZ'


def test_state_plate_choices():
    # 5% are Bharat series: random() at exactly 0.05 is not
    rng = Script('low', randoms=[0.05])
    assert plate_synth.random_plate(rng) == INDIAN_STATE_CODES[0] + '10001'
    assert rng.calls == [('random',), ('choice', (1, 2, 2, 2, 2)), ('choice', (0, 1, 1, 2, 2, 2, 2, 3)),
                         ('choice', tuple(INDIAN_STATE_CODES)), ('randint', 1, 9), ('randint', 1, 9999)]
    # a two-digit district: the series has up to two letters, and the district number is 01-99
    rng = Script('high')
    assert plate_synth.random_plate(rng) == INDIAN_STATE_CODES[-1] + '99ZZ9999'
    assert rng.calls == [('random',), ('choice', (1, 2, 2, 2, 2)), ('choice', (0, 1, 1, 2, 2, 2, 2)),
                         ('choice', tuple(INDIAN_STATE_CODES)), ('randint', 1, 99),
                         ('choice', plate_synth.LETTERS), ('choice', plate_synth.LETTERS), ('randint', 1, 9999)]


# --- drawing a plate ---------------------------------------------------------------------------------

COLOURS = ([((245, 245, 245), (15, 15, 15))] * 6 + [((235, 200, 40), (15, 15, 15))] * 3
           + [((20, 20, 20), (235, 200, 40)), ((30, 110, 40), (240, 240, 240))])
SEPARATORS = ('', ' ', ' ', '  ', '.', '-')


def expected_plate(text, font_file, bg, fg, sep, two_rows, strip, pad_x, pad_y, frame, screws, shift, around):
    """The plate render() should draw: the layout written out with the values the stand-in random
    generator gives. frame: outline width or None; screws: list of (x, y, grey); shift: the
    perspective corners' offset as a share of the plate (-0.06 or +0.06)."""
    font = ImageFont.truetype(font_file, 64)
    groups = plate_synth._groups(text)
    lines = [sep.join(groups[:2]), sep.join(groups[2:])] if two_rows else [sep.join(groups)]
    boxes = [font.getbbox(line) for line in lines]
    tw = max(b[2] - b[0] for b in boxes)                       # widest line
    th = max(b[3] - b[1] for b in boxes)                       # tallest line
    width = tw + 2 * pad_x + (34 if strip else 0)              # an IND strip adds 34 px on the left
    height = len(lines) * th + (len(lines) + 1) * pad_y // 2 + pad_y
    im = Image.new('RGB', (width, height), bg)
    draw = ImageDraw.Draw(im)
    if strip:
        draw.rectangle([4, 4, 30, height - 4], fill=(30, 60, 170))
        draw.text((7, height - 30), 'IND', fill=(240, 240, 240), font=ImageFont.truetype(FONT_FILES[0], 10))
    y = pad_y
    for line, b in zip(lines, boxes):                          # each line centred
        draw.text((pad_x + (34 if strip else 0) + (tw - (b[2] - b[0])) // 2 - b[0], y - b[1]), line,
                  fill=fg, font=font)
        y += th + pad_y // 2
    if frame:
        draw.rectangle([2, 2, width - 3, height - 3], outline=fg, width=frame)
    for x, y, grey in screws:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(grey, grey, grey))
    a = np.array(im)[:, :, ::-1].copy()                        # RGB to OpenCV's BGR
    h, w = a.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[w * .08 + shift * w, h * .15 + shift * h], [w * 1.08 + shift * w, h * .15 + shift * h],
                      [w * 1.08 + shift * w, h * 1.15 + shift * h], [w * .08 + shift * w, h * 1.15 + shift * h]])
    return cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (int(w * 1.16), int(h * 1.3)),
                               borderValue=around)


def test_render_low_end_two_rows_with_a_thin_frame():
    rng = Script('low')
    out = plate_synth.render('KA01AB1234', rng, FONT_FILES)
    expected = expected_plate('KA01AB1234', FONT_FILES[0], bg=(220, 220, 220), fg=(15, 15, 15), sep='',
                              two_rows=True, strip=False, pad_x=10, pad_y=8, frame=1, screws=[], shift=-0.06,
                              around=(0, 0, 0))
    assert np.array_equal(out, expected)
    assert rng.calls == ([('choice', tuple(COLOURS))] + [('randint', -25, 15)] * 3
                         + [('choice', tuple(FONT_FILES)), ('choice', SEPARATORS), ('random',), ('random',),
                            ('randint', 10, 30), ('randint', 8, 22), ('random',), ('randint', 1, 4),
                            ('randint', 0, 2)]
                         + [('uniform', -0.06, 0.06)] * 8 + [('randint', 20, 230)] + [('randint', -30, 30)] * 3)


def test_render_high_end_one_row_with_strip_frame_and_screws():
    rng = Script('high', randoms=[0.5, 0.0, 0.0])           # one row, IND strip, frame
    out = plate_synth.render('KA01AB1234', rng, FONT_FILES)
    font = ImageFont.truetype(FONT_FILES[1], 64)
    tw, th = (lambda b: (b[2] - b[0], b[3] - b[1]))(font.getbbox('KA-01-AB-1234'))
    width, height = tw + 2 * 30 + 34, th + 22 + 22 // 2 * 2
    expected = expected_plate('KA01AB1234', FONT_FILES[1], bg=(45, 125, 55), fg=(240, 240, 240), sep='-',
                              two_rows=False, strip=True, pad_x=30, pad_y=22, frame=4,
                              screws=[(width, height - 12, 200)] * 2, shift=0.06, around=(255, 255, 255))
    assert np.array_equal(out, expected)
    screw = [('randint', 0, width), ('randint', 0, 12), ('randint', 0, 12), ('choice', (12, height - 12))] \
        + [('randint', 60, 200)] * 3
    assert rng.calls == ([('choice', tuple(COLOURS))] + [('randint', -25, 15)] * 3
                         + [('choice', tuple(FONT_FILES)), ('choice', SEPARATORS), ('random',), ('random',),
                            ('randint', 10, 30), ('randint', 8, 22), ('random',), ('randint', 1, 4),
                            ('randint', 0, 2)] + screw * 2
                         + [('uniform', -0.06, 0.06)] * 8 + [('randint', 20, 230)] + [('randint', -30, 30)] * 3)


def test_render_chances_are_strict():
    # two rows below 12%, a strip below 40%, a frame below 70%: at exactly those, none of them
    rng = Script('low', randoms=[0.12, 0.4, 0.7])
    out = plate_synth.render('KA01AB1234', rng, FONT_FILES)
    expected = expected_plate('KA01AB1234', FONT_FILES[0], bg=(220, 220, 220), fg=(15, 15, 15), sep='',
                              two_rows=False, strip=False, pad_x=10, pad_y=8, frame=None, screws=[],
                              shift=-0.06, around=(0, 0, 0))
    assert np.array_equal(out, expected)



def test_render_strip_edges_without_a_frame():
    rng = Script('high', randoms=[0.5, 0.0, 0.9])          # one row, IND strip, no frame
    out = plate_synth.render('KA01AB1234', rng, FONT_FILES)
    font = ImageFont.truetype(FONT_FILES[1], 64)
    tw, th = (lambda b: (b[2] - b[0], b[3] - b[1]))(font.getbbox('KA-01-AB-1234'))
    width, height = tw + 2 * 30 + 34, th + 22 + 22 // 2 * 2
    expected = expected_plate('KA01AB1234', FONT_FILES[1], bg=(45, 125, 55), fg=(240, 240, 240), sep='-',
                              two_rows=False, strip=True, pad_x=30, pad_y=22, frame=None,
                              screws=[(width, height - 12, 200)] * 2, shift=0.06, around=(255, 255, 255))
    assert np.array_equal(out, expected)


@pytest.mark.parametrize('two_rows', [True, False])
def test_render_centres_text_that_starts_left_of_its_origin(two_rows):
    # 'J' reaches 4 px left of where the text starts (its box begins at x = -4); an odd padding
    # puts the second row half a pixel lower, rounded down.
    rng = Script('low', randoms=[0.0 if two_rows else 0.5, 0.9, 0.0], answers={('randint', 8, 22): 9})
    out = plate_synth.render('JK01AB1234', rng, FONT_FILES)
    assert ImageFont.truetype(FONT_FILES[0], 64).getbbox('JK01')[0] == -4
    expected = expected_plate('JK01AB1234', FONT_FILES[0], bg=(220, 220, 220), fg=(15, 15, 15), sep='',
                              two_rows=two_rows, strip=False, pad_x=10, pad_y=9, frame=1, screws=[],
                              shift=-0.06, around=(0, 0, 0))
    assert np.array_equal(out, expected)


@pytest.mark.parametrize('end, colours, bg', [
    ('low', COLOURS[9], (0, 0, 0)),               # black plate made darker: 20 - 25 stops at 0
    ('high', COLOURS[0], (255, 255, 255)),        # white plate made lighter: 245 + 15 stops at 255
])
def test_render_plate_colour_stays_in_range(end, colours, bg):
    rng = Script(end, randoms=[0.5, 0.9, 0.9], answers={('choice', tuple(COLOURS)): colours,
                                                       ('choice', tuple(FONT_FILES)): FONT_FILES[0],
                                                       ('choice', SEPARATORS): '',
                                                       ('randint', 0, 2): 0})
    out = plate_synth.render('KA01AB1234', rng, FONT_FILES)
    low = end == 'low'
    expected = expected_plate('KA01AB1234', FONT_FILES[0], bg=bg, fg=colours[1], sep='', two_rows=False,
                              strip=False, pad_x=10 if low else 30, pad_y=8 if low else 22, frame=None, screws=[],
                              shift=-0.06 if low else 0.06, around=(0, 0, 0) if low else (255, 255, 255))
    assert np.array_equal(out, expected)

# --- cropping like a detector -------------------------------------------------------------------------

def test_jitter_tight_crop():
    a = noise_image(100, 200)
    rng = Script('low')
    # 6% of the height off the top and bottom, 4% of the width off each side
    assert np.array_equal(plate_synth.jitter(a, rng), a[6:94, 8:192])
    assert rng.calls == [('uniform', -0.06, 0.12)] * 2 + [('uniform', -0.04, 0.08)] * 2


def test_jitter_loose_crop_repeats_the_edges():
    a = noise_image(100, 200)
    # 12% of the height added above and below, 8% of the width on each side
    expected = np.pad(a, ((12, 12), (16, 16), (0, 0)), mode='edge')
    assert np.array_equal(plate_synth.jitter(a, Script('high')), expected)


def test_jitter_by_nothing_and_by_mixed_amounts():
    a = noise_image(100, 200)
    assert np.array_equal(plate_synth.jitter(a, Script('low', uniforms=[0.0] * 4)), a)
    out = plate_synth.jitter(a, Script('low', uniforms=[0.05, -0.03, -0.02, 0.04]))   # +5, -3, -4, +8 px
    assert np.array_equal(out, np.pad(a, ((5, 0), (0, 8), (0, 0)), mode='edge')[:102, 4:])


# --- the degradations -------------------------------------------------------------------------

def test_jpeg_uses_the_quality_given():
    a = noise_image(40, 60)
    assert np.array_equal(plate_synth._jpeg(a, 40), jpeg(a, 40))


def test_blur_like_zoom_is_a_fixed_pipeline():
    a = noise_image(80, 300)
    s = cv2.resize(a, (round(300 * 20 / 80), 20), interpolation=cv2.INTER_AREA)       # 20 px high
    s = jpeg(cv2.GaussianBlur(s, (0, 0), 0.7), 35)
    expected = jpeg(cv2.resize(s, (s.shape[1] * 4, s.shape[0] * 4), interpolation=cv2.INTER_CUBIC), 60)
    assert np.array_equal(plate_synth.blur_like_zoom(a, 20), expected)


def degraded(a, eff, shrink, sigma, k, angle, q1, up, enlarge, q2, gain, offset, colour, seed, noise):
    """degrade() with every step switched on, written out with the values given."""
    h, w = a.shape[:2]
    s = cv2.resize(a, (max(8, round(w * eff / h)), eff), interpolation=shrink)
    s = cv2.GaussianBlur(s, (0, 0), sigma)
    kernel = np.zeros((k, k))
    kernel[k // 2] = 1                                          # a line through the middle...
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), angle, 1), (k, k))
    s = cv2.filter2D(s, -1, kernel / kernel.sum())             # ...turned by `angle`: motion blur
    s = jpeg(s, q1)
    out = cv2.resize(s, (round(s.shape[1] * up), round(s.shape[0] * up)), interpolation=enlarge)
    out = cv2.addWeighted(out, 1.6, cv2.GaussianBlur(out, (0, 0), 2), -0.6, 0)      # over-sharpened
    out = jpeg(out, q2)
    out = out.astype(np.float32) * gain + offset
    out = out * np.array(colour)
    out = out + np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


ALL_ON = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]     # not skipped; blur, motion blur, sharpen, colour cast, noise


def degrade_calls():
    return [('random',), ('uniform', 12, 42), ('choice', (cv2.INTER_AREA, cv2.INTER_LINEAR)), ('random',),
            ('uniform', 0.3, 1.0), ('random',), ('randint', 3, 5), ('uniform', 0, 180), ('randint', 15, 85),
            ('uniform', 1.0, 4.0), ('choice', (cv2.INTER_LINEAR, cv2.INTER_CUBIC)), ('random',),
            ('randint', 30, 90), ('uniform', 0.6, 1.3), ('uniform', -40, 40), ('random',)] \
        + [('uniform', 0.8, 1.2)] * 3 + [('random',), ('randint', 0, 1 << 30), ('uniform', 2, 10)]


def test_degrade_low_end_with_every_step():
    a = noise_image(60, 240)
    rng = Script('low', randoms=ALL_ON)
    out = plate_synth.degrade(a, rng)
    assert np.array_equal(out, degraded(a, eff=12, shrink=cv2.INTER_AREA, sigma=0.3, k=3, angle=0, q1=15, up=1.0,
                                        enlarge=cv2.INTER_LINEAR, q2=30, gain=0.6, offset=-40,
                                        colour=[0.8] * 3, seed=0, noise=2))
    assert rng.calls == degrade_calls()


def test_degrade_high_end_with_every_step():
    a = noise_image(60, 240)
    rng = Script('high', randoms=ALL_ON)
    out = plate_synth.degrade(a, rng)
    assert np.array_equal(out, degraded(a, eff=42, shrink=cv2.INTER_LINEAR, sigma=1.0, k=5, angle=180, q1=85,
                                        up=4.0, enlarge=cv2.INTER_CUBIC, q2=90, gain=1.3, offset=40,
                                        colour=[1.2] * 3, seed=1 << 30, noise=10))
    assert rng.calls == degrade_calls()


def test_degrade_chances_are_strict():
    # blur below 70%, motion blur below 30%, sharpening below 50%, a colour cast below 30% and
    # noise below 40%: at exactly those, none of them
    a = noise_image(60, 240)
    rng = Script('low', randoms=[0.15, 0.7, 0.3, 0.5, 0.3, 0.4])
    out = plate_synth.degrade(a, rng)
    s = jpeg(cv2.resize(a, (48, 12), interpolation=cv2.INTER_AREA), 15)
    expected = jpeg(cv2.resize(s, (48, 12), interpolation=cv2.INTER_LINEAR), 30).astype(np.float32) * 0.6 - 40
    assert np.array_equal(out, np.clip(expected, 0, 255).astype(np.uint8))
    assert ('uniform', 0.3, 1.0) not in rng.calls and ('randint', 3, 5) not in rng.calls


@pytest.mark.parametrize('strength, first, skipped', [
    (1.0, 0.149, True), (1.0, 0.15, False),      # 15% of plates are left sharp at full strength...
    (0.5, 0.224, True), (0.5, 0.225, False),     # ...and more at lower strength: 0.15 x (2 - strength)
])
def test_some_plates_skip_the_resolution_loss(strength, first, skipped):
    # Not skipped, the plate is shrunk to 12 / strength px high (the low end of 12-42 px).
    a = noise_image(60, 240)
    rng = Script('low', randoms=[first, 0.9, 0.9, 0.9, 0.9, 0.9])
    out = plate_synth.degrade(a, rng, strength)
    if skipped:
        assert np.array_equal(out, np.clip(a.astype(np.float32) * 0.6 - 40, 0, 255).astype(np.uint8))
    else:
        assert out.shape == (round(12 / strength), round(48 / strength), 3)


def test_degrade_default_strength_is_full():
    a = noise_image(60, 240)
    rng = Script('low', randoms=[0.149, 0.9, 0.9, 0.9, 0.9, 0.9])
    assert np.array_equal(plate_synth.degrade(a, rng), plate_synth.degrade(a, Script('low', [0.149] + [0.9] * 5), 1.0))
    assert rng.calls[1] != ('uniform', 12, 42)                   # skipped, as at strength 1


@pytest.mark.parametrize('strength, end, shape', [
    (2.0, 'low', (11, 8)),       # 12 / 2 = 6 px is raised to 11; a narrow plate is kept 8 px wide
    (0.3, 'high', (240, 48)),    # 42 / 0.3 = 140 px is capped at 60 (12 wide), then enlarged 4 times
])
def test_degraded_plate_height_is_kept_between_11_and_60_pixels(strength, end, shape):
    a = noise_image(100, 20)
    out = plate_synth.degrade(a, Script(end, randoms=[0.9] * 6), strength)
    assert out.shape[:2] == shape
