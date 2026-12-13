"""Synthetic Indian number plates, and the image degradations used to teach
the plate reader to cope with small, blurry, zoomed-in photos."""
import random
import re

import cv2
import numpy as np

from plate_formats import INDIAN_STATE_CODES

LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
# Bold and condensed sans fonts, close to the ones on Indian plates. Missing
# fonts are skipped; at least one must exist.
FONT_FILES = [
    '/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf',
    '/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf',
    '/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/System/Library/Fonts/Supplemental/Impact.ttf',
    '/System/Library/Fonts/Supplemental/Tahoma Bold.ttf',
    '/System/Library/Fonts/Supplemental/Verdana Bold.ttf',
    '/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf',
    '/System/Library/Fonts/Supplemental/Courier New Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf',
    'C:/Windows/Fonts/arialbd.ttf',
    'C:/Windows/Fonts/ARIALNB.TTF',
    'C:/Windows/Fonts/impact.ttf',
    'C:/Windows/Fonts/verdanab.ttf',
]


def fonts():
    import os

    found = [f for f in FONT_FILES if os.path.exists(f)]
    if not found:
        raise FileNotFoundError('No bold sans font found for synthetic plates; edit FONT_FILES in plate_synth.py.')
    return found


def random_plate(rng):
    """A random plate number in an Indian format (at most 10 characters)."""
    if rng.random() < 0.05:   # Bharat series: 22BH1234AA
        return f'{rng.randint(21, 26)}BH{rng.randint(0, 9999):04d}' + ''.join(rng.choice(LETTERS) for _ in range(rng.choice((1, 2))))
    district = rng.choice((1, 2, 2, 2, 2))
    series = rng.choice((0, 1, 1, 2, 2, 2, 2) + ((3,) if district == 1 else ()))
    return (rng.choice(INDIAN_STATE_CODES) + (f'{rng.randint(1, 9)}' if district == 1 else f'{rng.randint(1, 99):02d}')
            + ''.join(rng.choice(LETTERS) for _ in range(series)) + f'{rng.randint(1, 9999):04d}')


def _groups(text):
    m = re.match(r'^(\d{2})(BH)(\d{4})([A-Z]+)$', text) or re.match(r'^([A-Z]{2})(\d{1,2})([A-Z]*)(\d{4})$', text)
    return [g for g in m.groups() if g]


def render(text, rng, font_files):
    """Draw a plate: white, yellow, black or green, one or two rows, optional
    IND strip, frame and screws, then a slight perspective tilt."""
    from PIL import Image, ImageDraw, ImageFont

    bg, fg = rng.choice([((245, 245, 245), (15, 15, 15))] * 6 + [((235, 200, 40), (15, 15, 15))] * 3
                        + [((20, 20, 20), (235, 200, 40)), ((30, 110, 40), (240, 240, 240))])
    bg = tuple(int(np.clip(c + rng.randint(-25, 15), 0, 255)) for c in bg)
    font = ImageFont.truetype(rng.choice(font_files), 64)
    sep = rng.choice(['', ' ', ' ', '  ', '.', '-'])
    two_rows = rng.random() < 0.12
    g = _groups(text)
    lines = [sep.join(g[:2]), sep.join(g[2:])] if two_rows else [sep.join(g)]
    boxes = [font.getbbox(line) for line in lines]
    tw = max(b[2] - b[0] for b in boxes)
    th = max(b[3] - b[1] for b in boxes)
    strip = rng.random() < 0.4 and not two_rows
    pad_x, pad_y = rng.randint(10, 30), rng.randint(8, 22)
    width = tw + 2 * pad_x + (34 if strip else 0)
    height = len(lines) * th + (len(lines) + 1) * pad_y // 2 + pad_y
    im = Image.new('RGB', (width, height), bg)
    draw = ImageDraw.Draw(im)
    x0 = pad_x + (34 if strip else 0)
    if strip:
        draw.rectangle([4, 4, 30, height - 4], fill=(30, 60, 170))
        draw.text((7, height - 30), 'IND', fill=(240, 240, 240), font=ImageFont.truetype(font_files[0], 10))
    y = pad_y
    for line, b in zip(lines, boxes):
        draw.text((x0 + (tw - (b[2] - b[0])) // 2 - b[0], y - b[1]), line, fill=fg, font=font)
        y += th + pad_y // 2
    if rng.random() < 0.7:
        draw.rectangle([2, 2, width - 3, height - 3], outline=fg, width=rng.randint(1, 4))
    for _ in range(rng.randint(0, 2)):   # screws or dirt
        cx, cy = rng.randint(0, width), rng.choice((rng.randint(0, 12), height - rng.randint(0, 12)))
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=tuple(rng.randint(60, 200) for _ in range(3)))
    a = np.array(im)[:, :, ::-1].copy()
    h, w = a.shape[:2]
    m = 0.06
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[w * .08 + rng.uniform(-m, m) * w, h * .15 + rng.uniform(-m, m) * h],
                      [w * 1.08 + rng.uniform(-m, m) * w, h * .15 + rng.uniform(-m, m) * h],
                      [w * 1.08 + rng.uniform(-m, m) * w, h * 1.15 + rng.uniform(-m, m) * h],
                      [w * .08 + rng.uniform(-m, m) * w, h * 1.15 + rng.uniform(-m, m) * h]])
    g0 = rng.randint(20, 230)
    around = tuple(int(np.clip(g0 + rng.randint(-30, 30), 0, 255)) for _ in range(3))
    return cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (int(w * 1.16), int(h * 1.3)), borderValue=around)


def jitter(a, rng):
    """Crop like a detector would: each side a little too tight or too loose."""
    h, w = a.shape[:2]
    top, bottom = [int(rng.uniform(-0.06, 0.12) * h) for _ in range(2)]
    left, right = [int(rng.uniform(-0.04, 0.08) * w) for _ in range(2)]
    a = cv2.copyMakeBorder(a, max(0, top), max(0, bottom), max(0, left), max(0, right), cv2.BORDER_REPLICATE)
    H, W = a.shape[:2]
    return a[max(0, -top):H - max(0, -bottom), max(0, -left):W - max(0, -right)]


def _jpeg(a, quality):
    return cv2.imdecode(cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1], 1)


def degrade(a, rng, strength=1.0):
    """Random far-away / digital-zoom look: lose resolution, blur, compress,
    upscale (often over-sharpened, as phones do), then change exposure and add
    noise. Lower strength means milder damage."""
    h, w = a.shape[:2]
    if rng.random() < 0.15 * (2 - strength):
        out = a
    else:
        eff = int(np.clip(rng.uniform(12, 42) / max(strength, 0.3), 11, 60))   # plate height in pixels
        s = cv2.resize(a, (max(8, round(w * eff / h)), eff), interpolation=rng.choice((cv2.INTER_AREA, cv2.INTER_LINEAR)))
        if rng.random() < 0.7:
            s = cv2.GaussianBlur(s, (0, 0), rng.uniform(0.3, 1.0) * strength)
        if rng.random() < 0.3:   # motion blur
            k = rng.randint(3, 5)
            kernel = np.zeros((k, k))
            kernel[k // 2] = 1
            kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1), (k, k))
            s = cv2.filter2D(s, -1, kernel / max(kernel.sum(), 1e-6))
        s = _jpeg(s, rng.randint(15, 85))
        up = rng.uniform(1.0, 4.0)
        out = cv2.resize(s, (round(s.shape[1] * up), round(s.shape[0] * up)),
                         interpolation=rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC)))
        if rng.random() < 0.5:
            out = cv2.addWeighted(out, 1.6, cv2.GaussianBlur(out, (0, 0), 2), -0.6, 0)
        out = _jpeg(out, rng.randint(30, 90))
    out = out.astype(np.float32) * rng.uniform(0.6, 1.3) + rng.uniform(-40, 40)
    if rng.random() < 0.3:
        out = out * np.array([rng.uniform(0.8, 1.2) for _ in range(3)])
    if rng.random() < 0.4:
        out = out + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 10), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def blur_like_zoom(a, height, sigma=0.7, quality=35):
    """Fixed degradation used by evaluate.py: shrink the plate to `height`
    pixels, blur, JPEG-compress, and scale back up 4x."""
    h, w = a.shape[:2]
    s = cv2.resize(a, (max(8, round(w * height / h)), height), interpolation=cv2.INTER_AREA)
    s = _jpeg(cv2.GaussianBlur(s, (0, 0), sigma), quality)
    return _jpeg(cv2.resize(s, (s.shape[1] * 4, s.shape[0] * 4), interpolation=cv2.INTER_CUBIC), 60)


def seeded(seed):
    return random.Random(seed)
