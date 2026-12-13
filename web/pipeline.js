// The app's plate pipeline (app.py, plate_formats.py), ported to JavaScript so
// it can run in the browser with onnxruntime-web, or in Node for testing.
//
// Images are {data, width, height, channels}: 8-bit RGB (channels 3) or RGBA (4).

// --- image helpers -------------------------------------------------------------

// Bilinear resize of the region (x0, y0, w, h) of `img` to dw x dh RGB, with
// the same sampling as OpenCV's INTER_LINEAR (pixel centres, no antialiasing),
// which the app and its models use.
export function resizeBilinear(img, x0, y0, w, h, dw, dh) {
  const { data, width, channels } = img;
  const out = new Uint8Array(dw * dh * 3);
  const sx = w / dw, sy = h / dh;
  const xs = new Int32Array(dw), xf = new Float32Array(dw);
  for (let x = 0; x < dw; x++) {
    let f = (x + 0.5) * sx - 0.5, i = Math.floor(f);
    f -= i;
    if (i < 0) { i = 0; f = 0; }
    if (i >= w - 1) { i = w - 1; f = 0; }
    xs[x] = i; xf[x] = f;
  }
  for (let y = 0; y < dh; y++) {
    let f = (y + 0.5) * sy - 0.5, j = Math.floor(f);
    f -= j;
    if (j < 0) { j = 0; f = 0; }
    if (j >= h - 1) { j = h - 1; f = 0; }
    const r0 = (y0 + j) * width, r1 = (y0 + Math.min(j + 1, h - 1)) * width;
    for (let x = 0; x < dw; x++) {
      const i = xs[x], g = xf[x], i1 = Math.min(i + 1, w - 1);
      const a = (r0 + x0 + i) * channels, b = (r0 + x0 + i1) * channels;
      const c = (r1 + x0 + i) * channels, d = (r1 + x0 + i1) * channels;
      const o = (y * dw + x) * 3;
      for (let k = 0; k < 3; k++) {
        const top = data[a + k] + (data[b + k] - data[a + k]) * g;
        const bottom = data[c + k] + (data[d + k] - data[c + k]) * g;
        out[o + k] = Math.round(top + (bottom - top) * f);
      }
    }
  }
  return out;
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

function inside(a, b) {  // share of box a inside box b
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = (a[2] - a[0]) * (a[3] - a[1]);
  return area > 0 ? ix * iy / area : 0;
}

// Greedy non-maximum suppression; items are {box, conf}.
function nms(items, threshold) {
  const kept = [];
  for (const it of [...items].sort((p, q) => q.conf - p.conf)) {
    if (kept.every(k => iou(k.box, it.box) <= threshold)) kept.push(it);
  }
  return kept;
}

export function tileOrigins(length, tile, overlap) {
  if (length <= tile) return [0];
  const step = Math.floor(tile * (1 - overlap));
  const starts = new Set();
  for (let s = 0; s < length - tile; s += step) starts.add(s);
  starts.add(length - tile);
  return [...starts].sort((a, b) => a - b);
}

// --- plate format rule (plate_formats.py) ------------------------------------------

const DIGITS = '0123456789', LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
export const INDIAN_PATTERN = /^([A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-Z]{1,2})$/;

function* layouts(slots) {
  for (const district of [1, 2]) {
    for (const series of [0, 1, 2, 3]) {
      const l = ['L', 'L', ...Array(district).fill('D'), ...Array(series).fill('L'), 'D', 'D', 'D', 'D'];
      if (l.length <= slots) yield [l, true];
    }
  }
  for (const suffix of [1, 2]) {
    const l = ['D', 'D', 'B', 'H', 'D', 'D', 'D', 'D', ...Array(suffix).fill('L')];
    if (l.length <= slots) yield [l, false];
  }
}

// probs: array of slots, each a Float32Array over the alphabet.
export function greedy(probs, alphabet, padChar) {
  let text = '';
  const p = [];
  for (const row of probs) {
    let best = 0;
    for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
    text += alphabet[best];
    p.push(row[best]);
  }
  let end = text.length;
  while (end > 0 && text[end - 1] === padChar) end--;
  return [text.slice(0, end), p.slice(0, end)];
}

function stateAndDistrict(logp, alphabet, digits, districts) {
  let best = null;
  for (const [code, [lo, hi]] of Object.entries(districts)) {
    const base = logp[0][alphabet.indexOf(code[0])] + logp[1][alphabet.indexOf(code[1])];
    for (let n = lo; n <= hi; n++) {
      const number = digits === 1 ? String(n) : String(n).padStart(2, '0');
      if (number.length !== digits) continue;
      let score = base;
      for (let k = 0; k < number.length; k++) score += logp[2 + k][alphabet.indexOf(number[k])];
      if (best === null || score > best[0]) best = [score, code + number];
    }
  }
  return best[1];
}

export function indian(probs, alphabet, padChar, districts) {
  const logp = probs.map(row => Array.from(row, v => Math.log(Math.min(Math.max(v, 1e-9), 1))));
  const slots = logp.length;
  const digits = [...DIGITS].map(c => alphabet.indexOf(c)).filter(i => i >= 0);
  const letters = [...LETTERS].map(c => alphabet.indexOf(c)).filter(i => i >= 0);
  const pad = alphabet.indexOf(padChar);
  const prefix = { 1: stateAndDistrict(logp, alphabet, 1, districts), 2: stateAndDistrict(logp, alphabet, 2, districts) };
  let best = null;
  for (const [layout, hasState] of layouts(slots)) {
    const chosen = [];
    const li = layout.indexOf('L', 2);
    const start = li >= 0 ? li : layout.length - 4;
    layout.forEach((kind, i) => {
      if (hasState && i < start) chosen.push(alphabet.indexOf(prefix[start - 2][i]));
      else if (kind === 'L' || kind === 'D') {
        const options = kind === 'L' ? letters : digits;
        let o = options[0];
        for (const c of options) if (logp[i][c] > logp[i][o]) o = c;
        chosen.push(o);
      } else chosen.push(alphabet.indexOf(kind));
    });
    let score = chosen.reduce((s, c, i) => s + logp[i][c], 0);
    for (let i = chosen.length; i < slots; i++) score += logp[i][pad];
    if (best === null || score > best[0]) best = [score, chosen];
  }
  const [score, chosen] = best;
  return [chosen.map(c => alphabet[c]).join(''), chosen.map((c, i) => probs[i][c]), score / slots];
}

// 'auto' rule: the Indian reading when it is nearly as likely as the free one.
export function decode(probs, alphabet, padChar, districts, maxGap) {
  const [text, charProbs] = greedy(probs, alphabet, padChar);
  const [inText, inProbs, inScore] = indian(probs, alphabet, padChar, districts);
  const free = probs.reduce((s, row) => s + Math.log(Math.min(Math.max(Math.max(...row), 1e-9), 1)), 0) / probs.length;
  if (free - inScore <= maxGap) return [inText, inProbs, 'India'];
  return [text, charProbs, null];
}

// --- the pipeline ---------------------------------------------------------------------

export class PlateReader {
  // load(file) -> ONNX model bytes; options: session options for ort.
  static async create(ort, config, load, options = {}) {
    const r = new PlateReader();
    r.ort = ort;
    r.cfg = config;
    const session = async file => ort.InferenceSession.create(await load(file), options);
    r.detector = await session(config.detector.file);
    r.readers = {};
    for (const spec of [config.india, config.main, ...config.checks]) {
      r.readers[spec.file] = { spec, session: await session(spec.file) };
    }
    return r;
  }

  // Run the detector on one window; returns [{cls, box, conf}] in window pixels.
  async detectWindow(img, x0, y0, w, h, conf) {
    // Letterbox like Ultralytics: longest side to `size`, padded to a multiple of 32.
    const size = this.cfg.detector.size;
    const gain = Math.min(size / h, size / w);
    const nw = Math.max(Math.round(w * gain), 1), nh = Math.max(Math.round(h * gain), 1);
    const W = nw + ((size - nw) % 32), H = nh + ((size - nh) % 32);
    const left = Math.round((W - nw) / 2 - 0.1), top = Math.round((H - nh) / 2 - 0.1);
    const rgb = resizeBilinear(img, x0, y0, w, h, nw, nh);
    const plane = W * H;
    const input = new Float32Array(3 * plane).fill(114 / 255);
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) {
        const s = (y * nw + x) * 3, d = (y + top) * W + x + left;
        input[d] = rgb[s] / 255;
        input[plane + d] = rgb[s + 1] / 255;
        input[2 * plane + d] = rgb[s + 2] / 255;
      }
    }
    const feeds = { [this.detector.inputNames[0]]: new this.ort.Tensor('float32', input, [1, 3, H, W]) };
    const out = (await this.detector.run(feeds))[this.detector.outputNames[0]];
    const [, rows, anchors] = out.dims;
    const v = out.data, classes = rows - 4;
    const found = [];
    for (let a = 0; a < anchors; a++) {
      let cls = 0, score = v[4 * anchors + a];
      for (let c = 1; c < classes; c++) {
        if (v[(4 + c) * anchors + a] > score) { score = v[(4 + c) * anchors + a]; cls = c; }
      }
      if (score <= conf) continue;
      const cx = v[a], cy = v[anchors + a], bw = v[2 * anchors + a], bh = v[3 * anchors + a];
      found.push({ cls, box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], conf: score });
    }
    // Per-class NMS (IoU 0.7), then back to window pixels, as Ultralytics does.
    const kept = [];
    for (let c = 0; c < classes; c++) kept.push(...nms(found.filter(f => f.cls === c), 0.7));
    const gx = nw / w, gy = nh / h;
    return kept.sort((p, q) => q.conf - p.conf).slice(0, 300).map(f => ({
      ...f,
      box: f.box.map((t, i) => i % 2
        ? Math.min(Math.max((t - top) / gy, 0), h)
        : Math.min(Math.max((t - left) / gx, 0), w)),
    }));
  }

  // Plate boxes in image pixels, with tiles for large images (app._raw_detections).
  async detect(img, onProgress = () => {}) {
    const { width, height } = img;
    const tile = this.cfg.detector.tile;
    const conf = Math.min(0.25, this.cfg.detector.min_confidence);
    const windows = [[0, 0, width, height, false]];
    if (tile && Math.max(width, height) > 1.5 * tile) {
      for (const y of tileOrigins(height, tile, 0.25)) {
        for (const x of tileOrigins(width, tile, 0.25)) windows.push([x, y, Math.min(tile, width), Math.min(tile, height), true]);
      }
    }
    let found = [];
    for (const [n, [x0, y0, w, h, isTile]] of windows.entries()) {
      onProgress(n, windows.length);
      for (const f of await this.detectWindow(img, x0, y0, w, h, conf)) {
        const [x1, y1, x2, y2] = f.box;
        if (isTile && ((x1 < 2 && x0 > 0) || (y1 < 2 && y0 > 0) || (x2 > w - 2 && x0 + w < width) || (y2 > h - 2 && y0 + h < height))) continue;
        found.push({ cls: f.cls, box: [x1 + x0, y1 + y0, x2 + x0, y2 + y0], conf: f.conf });
      }
    }
    if (windows.length > 1) {
      const merged = [];
      for (const c of new Set(found.map(f => f.cls))) {
        const kept = [];
        for (const f of nms(found.filter(g => g.cls === c), 0.5)) {
          if (!kept.some(k => inside(f.box, k.box) > 0.8 || inside(k.box, f.box) > 0.8)) kept.push(f);
        }
        merged.push(...kept);
      }
      found = merged;
    }
    const plates = [];
    for (const f of found) {
      if (f.cls !== this.cfg.detector.plate_class || f.conf < this.cfg.detector.min_confidence) continue;
      const x1 = Math.max(Math.trunc(f.box[0]), 0), y1 = Math.max(Math.trunc(f.box[1]), 0);
      const x2 = Math.min(Math.trunc(f.box[2]), width), y2 = Math.min(Math.trunc(f.box[3]), height);
      if (x2 > x1 && y2 > y1) plates.push({ box: [x1, y1, x2, y2], confidence: f.conf });
    }
    return plates;
  }

  // One reader on one plate crop: [text, per-character probabilities, region].
  async readWith(spec, img, box) {
    const [x1, y1, x2, y2] = box;
    const rgb = resizeBilinear(img, x1, y1, x2 - x1, y2 - y1, 128, 64);
    const { session } = this.readers[spec.file];
    const out = await session.run({ [session.inputNames[0]]: new this.ort.Tensor('uint8', rgb, [1, 64, 128, 3]) });
    const names = session.outputNames;
    const plateName = names.includes('plate') ? 'plate' : names[0];
    const flat = out[plateName].data, n = spec.alphabet.length;
    const probs = [];
    for (let s = 0; s < spec.slots; s++) probs.push(flat.slice(s * n, (s + 1) * n));
    let [text, charProbs, region] = decode(probs, spec.alphabet, spec.pad_char, this.cfg.districts, this.cfg.auto_max_gap);
    if (region === null && names.includes('region') && spec.regions.length) {
      const r = out.region.data;
      let best = 0;
      for (let i = 1; i < r.length; i++) if (r[i] > r[best]) best = i;
      if (r[best] >= 0.8) region = spec.regions[best];
    }
    const keep = [...text].map((c, i) => /[A-Z0-9]/.test(c) ? i : -1).filter(i => i >= 0);
    return [keep.map(i => text[i]).join(''), keep.map(i => charProbs[i]), region];
  }

  // app.read_plate_fast, on the plate box padded by OCR_PAD.
  async read(img, box) {
    const [x1, y1, x2, y2] = box;
    const px = Math.trunc((x2 - x1) * this.cfg.ocr_pad), py = Math.trunc((y2 - y1) * this.cfg.ocr_pad);
    const crop = [Math.max(0, x1 - px), Math.max(0, y1 - py), Math.min(img.width, x2 + px), Math.min(img.height, y2 + py)];
    let checks = this.cfg.checks;
    let reading = await this.readWith(this.cfg.india, img, crop);
    if (reading[2] === 'India') checks = [];
    else reading = await this.readWith(this.cfg.main, img, crop);
    const [text, charProbs, region] = reading;
    if (!text) return { text: '', confidence: 0, region: null, alternatives: [] };
    const confidence = charProbs.length ? Math.min(...charProbs) : 0;
    const alternatives = [];
    for (const spec of checks) {
      const t = (await this.readWith(spec, img, crop))[0];
      if (t && t !== text && !alternatives.includes(t)) alternatives.push(t);
    }
    return { text, confidence, region, alternatives };
  }

  // detectImg: optionally a smaller copy of img to look for plates in (faster on
  // big photos); the plates are still read from the full-size img.
  async analyse(img, onProgress, detectImg = img) {
    const sx = img.width / detectImg.width, sy = img.height / detectImg.height;
    const found = (await this.detect(detectImg, onProgress)).map(p => ({
      ...p,
      box: [Math.trunc(p.box[0] * sx), Math.trunc(p.box[1] * sy),
            Math.min(Math.ceil(p.box[2] * sx), img.width), Math.min(Math.ceil(p.box[3] * sy), img.height)],
    }));
    const plates = [];
    for (const p of found) {
      const r = await this.read(img, p.box);
      plates.push({
        text: r.text, alternatives: r.alternatives, region: r.region,
        detection_confidence: p.confidence, ocr_confidence: r.confidence,
        uncertain: r.text.length < 2 || r.confidence < this.cfg.ocr_min_confidence || r.alternatives.length > 0,
        box: p.box,
      });
    }
    return plates;
  }
}
