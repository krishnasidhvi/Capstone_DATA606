// The demo page: load the models once, then read plates from chosen photos.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
import { PlateReader } from './pipeline.js';

const MAX_DETECT_SIDE = 1920;
const $ = id => document.getElementById(id);

// --- language ---------------------------------------------------------------------
// Hindi text comes from i18n.py (exported by web/build.py), keyed by the English.
let lang = 'en';
let HINDI = {};
const t = (key, vars = {}) => ((lang === 'hi' && HINDI[key]) || key).replace(/\{(\w+)\}/g, (_, k) => vars[k]);
const keyOf = el => (el.dataset.key ??= el.innerHTML.trim().replace(/\s+/g, ' '));

// The current status line and results, kept so a language switch can redraw them.
let statusMsg = null, lastResult = null;

function status(key, vars = {}, { isError = false, progress = null } = {}) {
  statusMsg = { key, vars, isError, progress };
  $('status-text').textContent = key ? t(key, vars) : '';
  $('status').className = isError ? 'error' : '';
  $('bar').hidden = progress === null;
  if (progress !== null) $('bar').value = progress;
}

function applyLanguage() {
  document.documentElement.lang = lang;
  document.title = t('Number Plate Reader: try it in your browser');
  for (const el of document.querySelectorAll('[data-t]')) el.innerHTML = t(keyOf(el));
  $('result').alt = t('Photo with detected plates outlined');
  const other = lang === 'hi' ? 'en' : 'hi';
  $('lang').textContent = other === 'hi' ? 'हिन्दी' : 'English';
  $('lang').lang = other;
  $('lang').href = `?lang=${other}`;
  if (statusMsg) status(statusMsg.key, statusMsg.vars, statusMsg);
  if (lastResult) showResult(lastResult);
}

async function setLanguage(choice) {
  lang = choice === 'hi' ? 'hi' : 'en';
  try { localStorage.setItem('lang', lang); } catch { /* private mode */ }
  if (lang === 'hi' && !Object.keys(HINDI).length) {
    try { HINDI = await (await fetch('models/hi.json')).json(); } catch { lang = 'en'; }
  }
  applyLanguage();
}

$('lang').addEventListener('click', e => {
  e.preventDefault();
  setLanguage(lang === 'hi' ? 'en' : 'hi');
  history.replaceState(null, '', `?lang=${lang}`);
});

// Fetch a model, keeping a copy in the browser's cache storage for later visits.
async function loadModel(file, version, onBytes) {
  const url = `models/${file}?v=${version}`;
  const cache = 'caches' in self ? await caches.open('plate-models') : null;
  const hit = cache && await cache.match(url);
  if (hit) {
    const buf = await hit.arrayBuffer();
    onBytes(buf.byteLength);
    return new Uint8Array(buf);
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not download ${file} (${res.status})`);
  const reader = res.body.getReader();
  const parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.length;
    onBytes(value.length);
  }
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const p of parts) { bytes.set(p, at); at += p.length; }
  if (cache) {
    // Drop older versions of this file, then keep this one.
    for (const key of await cache.keys()) if (key.url.includes(`/models/${file}?`)) await cache.delete(key);
    await cache.put(url, new Response(bytes));
  }
  return bytes;
}

async function setUp() {
  const config = await (await fetch('models/config.json', { cache: 'no-cache' })).json();
  const total = config.sizes ? Object.values(config.sizes).reduce((a, b) => a + b, 0) : 41e6;
  let loaded = 0;
  status('Loading the models (about {mb} MB, once; later visits use the saved copy)…', { mb: Math.round(total / 1e6) }, { progress: 0 });
  const onBytes = n => { loaded += n; statusMsg.progress = $('bar').value = Math.min(loaded / total, 1); };
  // WebGPU where the browser has it (much faster), otherwise WebAssembly on the CPU.
  // (?engine=cpu forces the CPU, for testing.)
  const cpuOnly = new URLSearchParams(location.search).get('engine') === 'cpu';
  const providers = 'gpu' in navigator && !cpuOnly ? ['webgpu', 'wasm'] : ['wasm'];
  let reader;
  try {
    reader = await PlateReader.create(ort, config, f => loadModel(f, config.version, onBytes), { executionProviders: providers });
    document.documentElement.dataset.engine = providers[0];
  } catch (err) {
    if (providers[0] !== 'webgpu') throw err;
    loaded = 0;  // WebGPU can fail on some drivers: retry on the CPU (models come from the cache)
    reader = await PlateReader.create(ort, config, f => loadModel(f, config.version, onBytes), { executionProviders: ['wasm'] });
    document.documentElement.dataset.engine = 'wasm';
  }
  return reader;
}

// Pixels of an image (file or URL), with phone photos turned upright.
async function pixels(source, maxSide) {
  const bitmap = await createImageBitmap(source, { imageOrientation: 'from-image' });
  const scale = maxSide ? Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height)) : 1;
  const w = Math.round(bitmap.width * scale), h = Math.round(bitmap.height * scale);
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, w, h);
  return { bitmap, data: ctx.getImageData(0, 0, w, h).data, width: w, height: h, channels: 4 };
}

function cardFor(plate, bitmap) {
  const card = document.createElement('div');
  card.className = 'card' + (plate.uncertain ? ' uncertain' : '');
  const [x1, y1, x2, y2] = plate.box;
  const crop = document.createElement('canvas');
  const scale = Math.max(1, 64 / (y2 - y1));
  crop.width = Math.round((x2 - x1) * scale);
  crop.height = Math.round((y2 - y1) * scale);
  crop.getContext('2d').drawImage(bitmap, x1, y1, x2 - x1, y2 - y1, 0, 0, crop.width, crop.height);
  crop.setAttribute('role', 'img');
  crop.setAttribute('aria-label', t('Close-up of detected plate'));
  card.append(crop);
  const add = (cls, text) => { const d = document.createElement('div'); d.className = cls; d.textContent = text; card.append(d); return d; };
  add('text', plate.text || '—');
  if (plate.region) add('meta', `${t('Region')}: ${plate.region}`);
  add('meta', `${t('Detection')} ${(plate.detection_confidence * 100).toFixed(0)}% · ${t('Reading')} ${(plate.ocr_confidence * 100).toFixed(0)}%`);
  if (!plate.text) add('flag', t('Could not read the characters'));
  else if (plate.uncertain) add('flag', t('Uncertain reading: check the close-up'));
  if (plate.alternatives.length) add('meta', `${t('Could also be')}: ${plate.alternatives.join(', ')}`);
  return card;
}

async function draw(bitmap, plates) {
  const maxSide = 1280, s = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = new OffscreenCanvas(Math.round(bitmap.width * s), Math.round(bitmap.height * s));
  const ctx = canvas.getContext('2d');
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const thick = Math.max(2, Math.round(Math.max(canvas.width, canvas.height) / 400));
  ctx.font = `bold ${thick * 7}px system-ui, sans-serif`;
  for (const p of plates) {
    const [x1, y1, x2, y2] = p.box.map(v => v * s);
    const colour = p.uncertain ? '#ffa500' : '#00c800';
    ctx.lineWidth = thick;
    ctx.strokeStyle = colour;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = p.text + (p.uncertain && p.text ? '?' : '');
    if (!label) continue;
    const tw = ctx.measureText(label).width, th = thick * 7;
    const ty = y1 - th - 10 > 0 ? y1 - th - 8 : y2 + 4;
    const tx = Math.max(0, Math.min(x1, canvas.width - tw - 8));
    ctx.fillStyle = colour;
    ctx.fillRect(tx, ty, tw + 8, th + 6);
    ctx.fillStyle = '#000';
    ctx.fillText(label, tx + 4, ty + th);
  }
  const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
  $('result').src = URL.createObjectURL(blob);
}

function showResult({ plates, seconds, bitmap }) {
  lastResult = { plates, seconds, bitmap };
  $('plates').replaceChildren(...plates.map(p => cardFor(p, bitmap)));
  $('summary').textContent = plates.length === 0 ? t('No number plate found in this photo.')
    : plates.length === 1 ? t('Found 1 plate in {s} s.', { s: seconds })
    : t('Found {n} plates in {s} s.', { n: plates.length, s: seconds });
}

let reader;
let busy = false;

async function run(source) {
  if (busy) return;
  busy = true;
  $('file').disabled = $('sample').disabled = true;
  try {
    status('Reading the photo…');
    const full = await pixels(source);
    const small = Math.max(full.width, full.height) > MAX_DETECT_SIDE ? await pixels(source, MAX_DETECT_SIDE) : full;
    const started = performance.now();
    const plates = await reader.analyse(full, (n, total) => {
      if (total > 1) status('Looking for plates… part {n} of {total}', { n: n + 1, total }, { progress: n / total });
    }, small);
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    showResult({ plates, seconds, bitmap: full.bitmap });
    await draw(full.bitmap, plates);
    $('out').hidden = false;
    status(null);
  } catch (err) {
    console.error(err);
    status('Could not read that image: {error}', { error: err.message }, { isError: true });
  } finally {
    busy = false;
    $('file').disabled = $('sample').disabled = false;
  }
}

$('file').addEventListener('change', e => { if (e.target.files[0]) run(e.target.files[0]); e.target.value = ''; });
$('sample').addEventListener('click', async () => run(await (await fetch('models/sample.jpg')).blob()));

// Language: ?lang=, else the last choice, else Hindi for Hindi browsers.
let saved = null;
try { saved = localStorage.getItem('lang'); } catch { /* private mode */ }
await setLanguage(new URLSearchParams(location.search).get('lang') || saved
  || (navigator.languages || [navigator.language]).some(l => /^hi\b/i.test(l)) && 'hi' || 'en');

try {
  reader = await setUp();
  $('file').disabled = $('sample').disabled = false;
  $('pick').classList.remove('disabled');
  status('Ready. Choose a photo, or try the sample.');
} catch (err) {
  console.error(err);
  status('The models could not be loaded: {error}. Try reloading the page.', { error: err.message }, { isError: true });
}
