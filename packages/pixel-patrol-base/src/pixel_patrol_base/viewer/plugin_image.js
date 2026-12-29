// The widget for a report on ONE image, built to give a first impression without opening the file:
// the stored slices as a hyperstack (channels, a position along every other axis, side views, zoom), the tiles coloured by a statistic, native-resolution
// close-ups at telling sites (slice-views processor), and flags for what stands out. The sidebar's dimension pins are respected.
// X and Y span the pictures and C holds the channels; every other axis is a stack axis, whatever the file calls it.

import { describeQualityMetric } from './quality_metrics.js';

const CHANNEL_RGB = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 255, 255], [255, 0, 255], [255, 255, 0]];   // red, green, blue, grey, cyan, magenta, yellow
const WARM = [[40, 20, 80], [150, 50, 100], [226, 120, 70], [250, 200, 120], [255, 247, 214]];   // low → high
// The statistics tiles are coloured by, close-ups sorted by and the drawer compares. Names come from ctx.plot.niceName and meanings
// from quality_metrics.js, as in the other widgets.
const STAT_COLUMNS = ['mean_intensity', 'min_intensity', 'max_intensity', 'std_intensity', 'laplacian_variance', 'spectral_slope',
                      'dark_clipping_fraction', 'bright_clipping_fraction', 'nan_fraction'];
const LOG_SCALE = new Set(['laplacian_variance']);
const SATURATED = 0.01;            // a tile with this share of its pixels at the largest value of the data type is saturated (the flag of the whole image uses it too)

// Tiles of one plane that a flag applies to. They are marked on the picture, so one can see where, not only that.
// A tile is blank when every pixel has the one lowest value of the plane; whatever else a tile holds is signal. The windows processor
// never picks these (`blank_tiles`).
function blankTiles(tiles) {
  const lowest = Math.min(...tiles.map(t => t.min_intensity).filter(Number.isFinite));
  return Number.isFinite(lowest) ? tiles.filter(t => t.min_intensity === lowest && t.max_intensity === lowest) : [];
}
const REGIONS = [
  { key: 'saturated', label: 'Saturated', colour: '255,0,170', about: 'tiles with pixels at the largest value the data type holds',
    find: (tiles) => tiles.filter(t => t.bright_clipping_fraction >= SATURATED) },
  { key: 'blank', label: 'Blank', colour: '0,160,255', about: 'tiles in which every pixel has the lowest value of the plane: no signal at all (never picked for close-ups)',
    find: blankTiles },
];

// A small report of what the plane holds that deserves a look: one row per flag with how many tiles it covers (also none). Hovering a row
// shows those tiles on the picture, clicking it keeps them there. `render(layers)` after every change of plane, with the overlay layers of
// the pictures; tile positions are fractions of the image, so any picture of the whole image can take them.
function regionMarks(leaves, img, view) {
  const panel = el('div', 'display:flex;flex-direction:column;gap:2px;width:366px;max-width:100%;box-sizing:border-box;padding:10px 12px;border:1px solid #dee2e6;border-radius:8px;background:#fff'), kept = new Set();
  let layers = [], hot = null, found = [];
  const paint = () => {
    const boxes = (r) => r.tiles.map(t =>
      el('div', `position:absolute;box-sizing:border-box;left:${100 * t.x / img.sizes.X}%;top:${100 * t.y / img.sizes.Y}%;width:${100 * t.w / img.sizes.X}%;height:${100 * t.h / img.sizes.Y}%;background:rgba(${r.colour},.3);outline:1px solid rgba(${r.colour},.9);outline-offset:-1px`));
    const shown = found.filter(r => r.key === hot || kept.has(r.key));
    for (const layer of layers) layer.replaceChildren(...shown.flatMap(boxes));
  };
  const render = (next = layers) => {
    layers = next;
    const total = leaves ? new Set(tilesNow(leaves, view, img).map(t => `${t.x},${t.y}`)).size : 0;
    found = REGIONS.map(r => ({ ...r, tiles: leaves ? r.find(tilesNow(leaves, view, img)) : [] }));
    panel.replaceChildren(el('div', 'font-size:12px;font-weight:600;color:#495057', 'In this plane'), ...found.map(r => {
      const none = !r.tiles.length, row = el('div', `display:flex;align-items:center;gap:8px;padding:3px 6px;border-radius:6px;font-size:13px;${none ? 'color:#868e96' : 'cursor:pointer'};${kept.has(r.key) && !none ? `background:rgba(${r.colour},.12);box-shadow:inset 0 0 0 1px rgba(${r.colour},.7)` : ''}`);
      row.append(el('span', `flex:0 0 auto;width:10px;height:10px;border-radius:2px;background:rgba(${r.colour},.55);outline:1px solid rgb(${r.colour})`),
                 el('span', 'flex:1 1 auto', r.label),
                 el('span', 'font:12px ui-monospace,monospace', none ? 'none' : `${r.tiles.length} of ${total} tiles`));
      row.title = `${r.about}. ${none ? '' : 'Hover to see where, click to keep it on the picture.'}`;
      if (!none) {
        row.onmouseenter = () => { hot = r.key; paint(); };
        row.onmouseleave = () => { hot = null; paint(); };
        row.onclick = () => { kept.has(r.key) ? kept.delete(r.key) : kept.add(r.key); render(); };
      }
      return row;
    }));
    const dots = el('label', 'display:flex;align-items:center;gap:8px;padding:6px 6px 0;font-size:13px;cursor:pointer;border-top:1px solid #e9ecef;margin-top:4px');
    const box = el('input'); box.type = 'checkbox'; box.checked = markers.dots;
    box.onchange = () => { markers.dots = box.checked; emit('markers'); };
    dots.append(box, 'Show close-up markers');
    panel.append(dots);
    paint();
  };
  return { panel, render };
}

const BTN = 'font:inherit;font-size:13px;padding:5px 12px;border:1px solid #ced4da;border-radius:6px;background:#fff;color:#343a40;cursor:pointer;line-height:1.2';
const SELECT = 'font:inherit;font-size:13px;padding:5px 8px;border:1px solid #ced4da;border-radius:6px;background:#fff;color:#343a40';
const FRAME = '0 0 0 1px #868e96';              // a hairline around every picture, so white borders in an image show
const LINE_X = 'rgba(0,200,255,.9)', LINE_Y = 'rgba(255,200,0,.9)';   // the cut at a fixed X (cyan) and at a fixed Y (yellow)
const LABEL = 'display:flex;gap:8px;align-items:center;font-size:13px;color:#495057';
const el = (tag, css = '', text) => {
  const e = document.createElement(tag);
  if (css) e.style.cssText = css;
  if (text != null) e.textContent = text;
  return e;
};
const num = (v) => (typeof v === 'bigint' ? Number(v) : v);
const numeric = (row) => Object.fromEntries(Object.entries(row).map(([k, v]) => [k, num(v)]));       // DuckDB hands integers back as BigInt
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : NaN; };
const mean = (a) => (a.length ? a.reduce((x, y) => x + y) / a.length : NaN);
const pct = (sorted, p) => sorted[Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1)))];
const unique = (a) => [...new Set(a)].sort((x, y) => x - y);
const nearest = (values, target) => values.reduce((a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a));

// ── the stored slices ─────────────────────────────────────────────────────────────────────────

// One result per loaded file (its schema object), so opening another report starts afresh. A failed load is not kept.
function perFile(compute) {
  const cache = new WeakMap();
  return (ctx) => {
    if (!cache.has(ctx.schema)) {
      const result = compute(ctx);
      cache.set(ctx.schema, result);
      result.catch(() => cache.delete(ctx.schema));
    }
    return cache.get(ctx.schema);
  };
}

const load = perFile((ctx) => readImage(ctx));

// The row of the image that has stored slices (a file the loader could not read as an image has none).
async function imageRow(ctx) {
  const [row] = await ctx.queryRows(`SELECT * FROM pp_data ${ctx.schema.allCols.includes('slice_views') ? 'WHERE "slice_views" IS NOT NULL' : ''} LIMIT 1`);
  return row;
}

const UNNAMED = /^Channel:\d+/;                       // what bioio calls a channel the file does not name
const channelNames = (row, n) => Array.from({ length: n }, (_, i) => { const name = Array.from(row?.channel_names ?? [])[i]; return !name || UNNAMED.test(name) ? `Channel ${i + 1}` : name; });

async function readImage(ctx) {
  const header = await imageRow(ctx);
  const letters = [...new Set([...String(header?.dim_order ?? '').toUpperCase(), 'X', 'Y', 'C'])];
  const sizes = Object.fromEntries(letters.map(L => [L, Number(num(header?.[`size_${L}`]) ?? 1) || 1]));
  const stack = letters.filter(L => !'XYC'.includes(L) && sizes[L] > 1);
  const channels = channelNames(header, sizes.C);
  const slices = header?.slice_views ? await readSlices(header.slice_views) : [];
  const planes = slices.filter(s => s.kind === 'xy');
  slices.push(...await readWindows(ctx, sizes, stack, planes));
  const positions = Object.fromEntries(stack.map(a => [a, unique(planes.map(s => s.pos[a]))]));
  const mid = Object.fromEntries(stack.map(a => [a, median(positions[a])]));
  const depth = slices.find(s => s.kind === 'xd')?.axis ?? null, cropAxis = slices.find(s => s.kind === 'crop')?.axis ?? null;
  const spacing = (L) => { const v = Number(num(header?.[`pixel_size_${L}`])); return Number.isFinite(v) && v > 0 ? v : null; };
  const ratio = (L) => (depth && spacing(depth) && spacing(L) ? spacing(depth) / spacing(L) : 1);
  return {
    header, sizes, stack, positions, mid, depth, cropAxis, channels, slices, ratio: { X: ratio('X'), Y: ratio('Y') },
    dtype: String(header?.dtype ?? ''), named: Array.from(header?.channel_names ?? []).some(n => n && !UNNAMED.test(n)),
  };
}

async function readSlices(blob) {
  const bytes = blob instanceof Uint8Array ? blob : new Uint8Array(blob);
  const n = new DataView(bytes.buffer, bytes.byteOffset).getUint32(4, true);
  const listing = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))).slices;
  const png = bytes.subarray(8 + n);
  return Promise.all(listing.map(async s => ({
    ...s, bitmap: await createImageBitmap(new Blob([png.subarray(s.offset, s.offset + s.length)], { type: 'image/png' })),
  })));
}

// The windows are rows of their own (type 'window'): the tile's own statistics, a picture of the whole tile, a crop of it at full
// resolution (none for a tile no larger than the picture), and side views along Z through the crop.
// Their grey levels are put on the scale of the stored planes, so one grey window in the report serves both.
async function readWindows(ctx, sizes, stack, planes) {
  const cols = ctx.schema.allCols;
  if (!cols.includes('window_rank')) return [];
  const { q } = ctx.sql, stats = STAT_COLUMNS.filter(c => cols.includes(c));
  const optional = ['window_why', 'window_dtype', 'window_tile', 'window_pixels', 'window_crop_x', 'window_crop_y', 'window_side_from', 'window_side_x', 'window_side_y',
                    'thumbnail', 'thumbnail_norm_min', 'thumbnail_norm_max'].filter(c => cols.includes(c));   // the last three: windows made as 8-bit thumbnails
  const wanted = [...ctx.schema.dimCols, ...stack.map(a => `size_${a}`), 'size_X', 'window_rank', ...optional, ...stats];
  const rows = (await ctx.queryRows(`SELECT ${wanted.map(q).join(', ')} FROM pp_all WHERE "type" = 'window'`)).map(numeric);
  const sites = new Map(), slices = [], depth = stack.includes('Z') ? 'Z' : null;
  for (const r of rows) {
    const c = r.dim_c ?? 0, where = `${r.dim_x},${r.dim_y}`;
    if (!sites.has(where)) sites.set(where, sites.size);
    const pos = Object.fromEntries(stack.map(a => [a, planeIn(planes, a, r[`dim_${a.toLowerCase()}`] ?? 0, r[`size_${a}`] ?? 1)]));
    const plane = planes.find(p => p.c === c), from = [r.thumbnail_norm_min, r.thumbnail_norm_max], to = [plane?.lo ?? from[0], plane?.hi ?? from[1]];
    const common = { c, k: sites.get(where), pos, lo: to[0], hi: to[1] };
    const edge = (blob) => Math.round(Math.sqrt(blob.byteLength / ARRAYS[r.window_dtype].BYTES_PER_ELEMENT));
    const tile = r.window_tile ? await valuesGrey(r.window_tile, r.window_dtype, edge(r.window_tile), edge(r.window_tile), to) : null;
    const crop = r.window_pixels ? await valuesGrey(r.window_pixels, r.window_dtype, edge(r.window_pixels), edge(r.window_pixels), to)
      : tile ?? await regrey(rgbaGrey(r.thumbnail), from, to);
    slices.push({ ...common, kind: 'crop', x: r.dim_x, y: r.dim_y, size: r.size_X ?? crop.width, w: crop.width, h: crop.height, why: r.window_why ?? '', rank: r.window_rank,
                  stats: Object.fromEntries(stats.map(s => [s, r[s]])), bitmap: crop,
                  tile: r.window_pixels ? tile : null, cropAt: r.window_pixels ? { x: r.window_crop_x, y: r.window_crop_y, size: crop.width } : null });
    for (const [kind, blob] of [['crop_xd', r.window_side_x], ['crop_yd', r.window_side_y]]) {
      if (!blob || !depth) continue;
      const bytes = blob instanceof Uint8Array ? blob : new Uint8Array(blob), d0 = r.window_side_from;
      let bitmap;
      if (isPng(bytes)) bitmap = await regrey(await createImageBitmap(new Blob([bytes], { type: 'image/png' })), from, to);
      else { const n = bytes.byteLength / ARRAYS[r.window_dtype].BYTES_PER_ELEMENT / crop.width, [w, h] = kind === 'crop_xd' ? [crop.width, n] : [n, crop.width]; bitmap = await valuesGrey(bytes, r.window_dtype, w, h, to); }
      slices.push({ ...common, kind, axis: depth, d0, d1: d0 + (kind === 'crop_xd' ? bitmap.height : bitmap.width), w: bitmap.width, h: bitmap.height, bitmap });
    }
  }
  const crops = slices.filter(s => s.kind === 'crop');
  const steps = stack.find(a => new Set(crops.map(s => s.pos[a])).size > 1) ?? stack[0] ?? null;     // the axis the windows are kept along
  crops.forEach(s => { s.axis = steps; });
  return slices;
}

// A window row names the block of an axis it was cut in; the stored plane inside that block is where it sits on the slider.
function planeIn(planes, axis, start, size) {
  const at = planes.map(p => p.pos[axis]).find(v => v >= start && v < start + size);
  return at ?? start + Math.floor(size / 2);
}

// The RGBA bytes of a stored thumbnail as an image whose red channel is the grey level.
function rgbaGrey(bytes) {
  const px = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), size = Math.round(Math.sqrt(px.length / 4));
  return new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, px.length), size, size);
}

// The same grey levels on another scale: stored values from[0]..from[1] on 0..255, put onto to[0]..to[1].
async function regrey(source, from, to) {
  const c = el('canvas'), w = source.width, h = source.height;
  c.width = w; c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  if (source instanceof ImageData) g.putImageData(source, 0, 0); else g.drawImage(source, 0, 0);
  const d = g.getImageData(0, 0, w, h), px = d.data, span = Math.max(1e-9, to[1] - to[0]);
  const lut = Uint8Array.from({ length: 256 }, (_, v) => Math.max(0, Math.min(255, Math.round((from[0] + v / 255 * (from[1] - from[0]) - to[0]) / span * 255))));
  for (let i = 0; i < px.length; i += 4) { px[i] = px[i + 1] = px[i + 2] = lut[px[i]]; px[i + 3] = 255; }
  g.putImageData(d, 0, 0);
  return createImageBitmap(c);
}

// Raw values in the image's own data type (a window's pixels or side view) as grey levels on the scale of the stored planes: not squeezed to 8 bits first.
const ARRAYS = { uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array, uint32: Uint32Array, int32: Int32Array, float32: Float32Array, float64: Float64Array };
function valuesGrey(blob, dtype, w, h, to) {
  const bytes = blob instanceof Uint8Array ? blob : new Uint8Array(blob);
  const v = new (ARRAYS[dtype] ?? Float32Array)(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)), span = Math.max(1e-9, to[1] - to[0]);
  const px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) { const g = Math.round((v[i] - to[0]) / span * 255); px[4 * i] = px[4 * i + 1] = px[4 * i + 2] = g; px[4 * i + 3] = 255; }
  return createImageBitmap(new ImageData(px, w, h));
}
const isPng = (b) => b[0] === 0x89 && b[1] === 0x50;       // windows made before the pixels were kept as floats

// What the report shows of each channel: a window of its stored grey levels (0–255), picked on the histogram.
const display = { win: {} };
const shadeCache = new WeakMap();
function shade(s) {             // the stored slice with its channel's window applied; the bitmap itself when untouched
  const [a, b] = display.win[s.c] ?? [0, 255];
  if (a === 0 && b === 255) return s.bitmap;
  const cache = shadeCache.get(s.bitmap) ?? shadeCache.set(s.bitmap, new Map()).get(s.bitmap);
  const key = `${a}|${b}`;
  if (!cache.has(key)) {
    if (cache.size > 6) cache.clear();
    const c = el('canvas'); c.width = s.bitmap.width; c.height = s.bitmap.height;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(s.bitmap, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height), px = d.data;
    const lut = Uint8Array.from({ length: 256 }, (_, v) => Math.max(0, Math.min(255, Math.round((v - a) / Math.max(1e-9, b - a) * 255))));
    for (let i = 0; i < px.length; i += 4) px[i] = px[i + 1] = px[i + 2] = lut[px[i]];
    g.putImageData(d, 0, 0);
    cache.set(key, c);
  }
  return cache.get(key);
}

// One colour per channel, however many there are: the first few are the usual ones, then hues spread around the wheel.
function hueRgb(i) {
  const h = (i * 137.508) % 360, f = (n) => { const k = (n + h / 60) % 6; return Math.round(255 * (1 - 0.75 * Math.max(0, Math.min(k, 4 - k, 1)))); };
  return [f(5), f(3), f(1)];
}
const colours = (n) => (n === 1 ? [[255, 255, 255]] : Array.from({ length: n }, (_, i) => CHANNEL_RGB[i] ?? hueRgb(i)));
const rgbCss = (rgb) => `rgb(${rgb.join(',')})`;

// Grey picture tinted with a colour; several of them added up make a composite.
// One scratch canvas does all the tinting: a new canvas per layer per redraw piles up garbage the browser then has to collect.
const scratch = el('canvas');
function tinted(draw, w, h, rgb) {
  scratch.width = w; scratch.height = h;           // resizing also clears and resets it
  const g = scratch.getContext('2d');
  draw(g);
  g.globalCompositeOperation = 'multiply';
  g.fillStyle = rgbCss(rgb);
  g.fillRect(0, 0, w, h);
  return scratch;
}

function composite(canvas, layers) {            // layers: [{ draw(g), rgb }], all of canvas size
  const g = canvas.getContext('2d');
  g.globalCompositeOperation = 'source-over';
  g.fillStyle = '#000';
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.globalCompositeOperation = 'lighter';
  for (const { draw, rgb } of layers) g.drawImage(tinted(draw, canvas.width, canvas.height, rgb), 0, 0);
}

// ── sidebar pins ──────────────────────────────────────────────────────────────────────────────

function pins(ctx) {
  try { return ctx.sql.pinnedDims(); } catch { return {}; }
}

// ── picture helpers ──────────────────────────────────────────────────────────────────────────────

const samePlace = (a, b) => Object.keys(a).every(k => a[k] === b[k]);
const placeAt = (img, axis, value) => ({ ...img.mid, [axis]: value });

function slider(label, values, current, onInput, shown = (v) => v + 1) {
  const box = el('div');
  const row = el('label', 'display:flex;flex-direction:column;gap:2px;font-size:13px;color:#495057');      // the value sits right above its slider
  const out = el('span', 'font-variant-numeric:tabular-nums');
  const input = Object.assign(el('input', 'width:180px;margin:0;accent-color:#1c7ed6'), { type: 'range', min: 0, max: values.length - 1, value: values.indexOf(current) });
  const show = () => { out.textContent = `${label} ${shown(values[+input.value])}`; };
  input.oninput = () => { show(); onInput(values[+input.value]); };
  show();
  box.set = (v) => { input.value = values.indexOf(v); show(); };
  row.append(out, input);
  box.append(row);
  return box;
}

// The stored plane of a channel closest to a position: the planes vary one axis at a time, so a pinned combination may not be among them.
function nearestPlane(img, c, pos) {
  const distance = (s) => img.stack.reduce((sum, a) => sum + Math.abs(s.pos[a] - pos[a]), 0);
  return img.slices.filter(s => s.kind === 'xy' && s.c === c).reduce((best, s) => (!best || distance(s) < distance(best) ? s : best), null);
}

function paintStored(img, rgb, target, kind, view = store, windowed = true) {   // the shown channels of the stored slice, added up
  const layers = [...view.on].map(c => (kind === 'xy' ? nearestPlane(img, c, view.pos) : img.slices.find(s => s.kind === kind && s.c === c))).filter(Boolean);
  if (!layers.length) return false;
  target.width = layers[0].w; target.height = layers[0].h;
  composite(target, layers.map(s => ({ draw: g => g.drawImage(windowed ? shade(s) : s.bitmap, 0, 0), rgb: rgb[s.c] })));
  return true;
}

// Side views are drawn to scale: a step along the depth axis is as long as its spacing says. When the whole stack does not fit in `room`
// screen pixels, the part around the current plane is shown and its borders fade out where the stack goes on.
function depthWindow(lo, hi, centre, zr, pxPer, room) {
  const t = Math.max(4, Math.min(room, (hi - lo) * zr * pxPer));
  const n = Math.min(hi - lo, t / (zr * pxPer));
  return { t: Math.round(t), from: Math.max(lo, Math.min(hi - n, centre + 0.5 - n / 2)), n };
}

// Half a position or more cut off an end: less is not worth a fade.
const cutOff = (win, lo, hi) => ({ before: win.from > lo + 0.5, after: win.from + win.n < hi - 0.5 });

function fadeEdges(node, kind, win, lo, hi) {
  const { before, after } = cutOff(win, lo, hi), edge = 24;
  node.style.webkitMaskImage = node.style.maskImage = !before && !after ? 'none'
    : `linear-gradient(${kind.endsWith('xd') ? 'to bottom' : 'to right'}, ${before ? 'transparent' : '#000'} 0, #000 ${edge}px, #000 calc(100% - ${edge}px), ${after ? 'transparent' : '#000'} 100%)`;
}

// `span` is the range of depth positions the stored side view covers; `along` the screen length of its in-plane axis.
function paintSide(canvas, layers, kind, win, span, along, smooth) {
  const [cw, ch] = kind.endsWith('xd') ? [along, win.t] : [win.t, along];
  canvas.width = cw; canvas.height = ch;
  const f0 = (win.from - span[0]) / (span[1] - span[0]), fn = win.n / (span[1] - span[0]);
  composite(canvas, layers.map(({ s, rgb }) => ({
    rgb, draw: (g) => {
      g.imageSmoothingEnabled = smooth;
      const src = kind.endsWith('xd') ? [0, f0 * s.h, s.w, fn * s.h] : [f0 * s.w, 0, fn * s.w, s.h];
      g.drawImage(shade(s), ...src, 0, 0, cw, ch);
    },
  })));
}

const framed = (...children) => { const box = el('div', `position:relative;line-height:0;box-shadow:${FRAME}`); box.append(...children); return box; };
const vline = (at) => el('div', `position:absolute;top:0;bottom:0;width:1px;left:${at}%;background:${LINE_X}`);
const hline = (at) => el('div', `position:absolute;left:0;right:0;height:1px;top:${at}%;background:${LINE_Y}`);
const gridCell = (node, r, c, more = {}) => { Object.assign(node.style, { gridRow: r, gridColumn: c, ...more }); return node; };

const sideName = (kind, depth) => kind.at(-2).toUpperCase() + depth;
const sideTag = (text = '') => el('span', 'position:absolute;left:3px;top:2px;font:600 10px/1.4 ui-monospace,monospace;white-space:nowrap;color:#fff;background:rgba(0,0,0,.55);padding:0 5px;border-radius:3px;pointer-events:none', text);

function pinBadge(text) {
  return el('span', 'display:inline-flex;gap:6px;align-items:center;font-size:12px;font-weight:600;padding:4px 10px;border-radius:12px;background:#e7f5ff;color:#1864ab;border:1px solid #74c0fc', `📌 ${text} · from the sidebar`);
}

// ── what the three widgets share ──────────────────────────────────────────────────────────────
// The image, its tile statistics and its close-ups are separate widgets about one image. They share a view (channels,
// positions along the other axes, the displayed range), a hover and a selected close-up: change one in any widget and the others follow, and the
// selected close-up opens in the report's side panel. The sidebar's pins decide where the view starts.

const markers = { dots: true };            // the dots that mark the close-ups; the outline of the selected or hovered one stays whatever this says
const store = { key: null, ctx: null, img: null, pos: {}, on: new Set(), sel: null, hover: null, hoverSite: null, panel: false, follows: new Map() };

const allChannels = (img) => img.channels.map((_, i) => i);

function initialView(img, pin) {
  const pinned = (a) => pin[a.toLowerCase()];
  return { pos: Object.fromEntries(img.stack.map(a => [a, pinned(a) != null ? nearest(img.positions[a], pinned(a)) : img.mid[a]])),
           on: new Set(pin.c != null ? [Math.min(pin.c, img.sizes.C - 1)] : allChannels(img)) };
}

const wholeImageStats = async (ctx) => (store.stats = (await channelStats(ctx).catch(() => [])).filter(r => r.counts || Number.isFinite(r.min_intensity)));

function share(ctx, img) {
  const pin = pins(ctx), key = JSON.stringify(pin);
  const fresh = store.img !== img;                   // another file
  Object.assign(store, { ctx, img });
  if (fresh) store.stats = null;
  if (!store.stats) wholeImageStats(ctx).then(() => { if (store.panel) showPanel(); });
  if (fresh || store.key !== key) {
    Object.assign(store, initialView(img, pin), { key, sel: null, hover: null, hoverSite: null });
    display.win = {};
    panelOn = null;
  }
  return pin;
}

function follow(container, fn) { store.follows.set(container, { fn, seen: false }); }

function emit(what) {         // 'view' (channels, positions), 'window' (displayed range), 'hover', 'select'
  for (const [container, f] of [...store.follows]) {
    f.seen ||= container.isConnected;
    if (f.seen && !container.isConnected) { store.follows.delete(container); continue; }
    try { f.fn(what); } catch (err) { console.warn('[image widgets]', err); }
  }
  if (what !== 'hover') refreshPanel();
}

const rafOnce = (fn) => { let id = 0; return () => { cancelAnimationFrame(id); id = requestAnimationFrame(fn); }; };
const refreshPanel = rafOnce(() => { if (store.panel) showPanel(); });          // a drag changes the window many times a frame

function setHover(point, site = null) {
  store.hover = point; store.hoverSite = site;
  emit('hover');
}

function depthOf(img) {
  const axis = img.cropAxis;
  return { axis, name: axis ?? '', depths: axis ? unique(img.slices.filter(s => s.kind === 'crop').map(s => s.pos[axis])) : [] };
}
const depthNow = (d, pos = store.pos) => (d.depths.length ? nearest(d.depths, pos[d.axis]) : null);
const sitesNow = (img, d, pos = store.pos) => cropSites(img, d.axis, depthNow(d, pos));

// Every close-up (a site at one stored depth) with the crops of the given channels, in one list: by depth, then by rank.
function closeupList(img, channels) {
  const d = depthOf(img);
  return (d.depths.length ? d.depths : [null]).flatMap(depth => cropSites(img, d.axis, depth).sort((a, b) => a.rank - b.rank)
    .map(site => ({ site, layers: cropLayers(img, site.k, depth, channels) })).filter(e => e.layers.length));
}

function select(site) {
  const axis = store.img.cropAxis;
  if (axis) store.pos = placeAt(store.img, axis, site.depth);
  store.sel = site.uid;
  store.panel = true;
  emit('view');
}

function panelClosed() { store.panel = false; store.sel = null; emit('select'); }

function showPanel() {
  const { ctx, img } = store;
  ctx.panel.open({ build: (body) => buildPanel(body, img), onClose: panelClosed });
}

// ── the sites on a picture ────────────────────────────────────────────────────────────────────

// A site is a dot at its centre; the selected or hovered one shows its whole square.
function siteBox(s, f) {
  const full = s.uid === store.sel || s.uid === store.hoverSite;
  if (!full && !markers.dots) return null;
  const b = el('div', 'position:absolute;box-sizing:border-box;' + (full
    ? `border:2px solid ${s.uid === store.sel ? '#fcc419' : '#4dabf7'};box-shadow:0 0 0 1px #000;z-index:${s.uid === store.sel ? 2 : 1}`
    : 'width:9px;height:9px;border-radius:50%;background:#ffd43b;border:1.5px solid #000;box-shadow:0 0 0 1.5px #fff,0 0 4px 2px rgba(0,0,0,.45);transform:translate(-50%,-50%)'));
  if (full) Object.assign(b.style, { left: f.left, top: f.top, width: f.width, height: f.height });
  else Object.assign(b.style, { left: f.cx, top: f.cy });
  b.dataset.dot = full ? '' : '1';
  return b;
}

function paintSites(layer, sites, W, H) {
  const frac = (s) => ({ left: `${100 * s.x / W}%`, top: `${100 * s.y / H}%`, width: `${100 * s.size / W}%`, height: `${100 * s.size / H}%`,
                         cx: `${100 * (s.x + s.size / 2) / W}%`, cy: `${100 * (s.y + s.size / 2) / H}%` });
  layer.replaceChildren(...sites.map(s => siteBox(s, frac(s))).filter(Boolean));
}

// The site under a point, or whose dot is within `reach` of it (in the picture's own units).
const siteAt = (sites, px, py, reach = 0) => sites.find(s => (px >= s.x && px < s.x + s.size && py >= s.y && py < s.y + s.size)
  || Math.hypot(px - (s.x + s.size / 2), py - (s.y + s.size / 2)) <= reach);

// ── tiles shared by the widgets ───────────────────────────────────────────────────────────────

const leavesOf = perFile((ctx) => fetchLeaves(ctx));
const loadLeaves = (ctx) => leavesOf(ctx).catch(() => null);

function tileGeom(leaves, img) {
  const grid = gridOf(leaves.rows), xs = unique(leaves.rows.map(r => r.x)), ys = unique(leaves.rows.map(r => r.y));
  return { grid, tw: xs.length > 1 ? xs[1] - xs[0] : img.sizes.X, th: ys.length > 1 ? ys[1] - ys[0] : img.sizes.Y };
}

const blockFor = (leaves, L, v) => { const all = unique(leaves.rows.map(r => r[L])); return all.findLast(b => b <= v) ?? all[0]; };

let tileCache = { key: '', leaves: null, tiles: [] };
function tilesNow(leaves, view, img) {
  const key = `${JSON.stringify(view.pos)}|${[...view.on]}`;
  if (tileCache.leaves === leaves && tileCache.key === key) return tileCache.tiles;
  const want = Object.fromEntries(img.stack.filter(a => leaves.letters.includes(a.toLowerCase())).map(a => [a.toLowerCase(), blockFor(leaves, a.toLowerCase(), view.pos[a])]));
  const rows = leaves.rows.filter(r => Object.entries(want).every(([L, v]) => r[L] === v) && (!leaves.letters.includes('c') || view.on.has(r.c ?? 0)));
  const byPos = new Map();
  for (const t of rows) {
    const k = `${t.x},${t.y}`;
    if (!byPos.has(k)) byPos.set(k, { x: t.x, y: t.y, w: t.w, h: t.h, parts: [] });
    byPos.get(k).parts.push(t);
  }
  const tiles = [...byPos.values()].map(t => ({
    ...t, ...Object.fromEntries(leaves.metrics.map(m => [m, mean(t.parts.map(p => p[m]).filter(Number.isFinite))])),
  }));
  tileCache = { key, leaves, tiles };
  return tiles;
}

const tileAtPoint = (tiles, geo, px, py) => tiles.find(t => geo.grid.col(t) === Math.floor(px / geo.tw) && geo.grid.row(t) === Math.floor(py / geo.th));
const metricsOf = (leaves, ctx) => (leaves ? STAT_COLUMNS.filter(c => leaves.metrics.includes(c)).map(c => [c, ctx.plot.niceName(c), LOG_SCALE.has(c)]) : []);

// What the tiles are measured over, so nobody mistakes a block of slices for the single slice on screen.
function coverage(leaves, img, view) {
  const spans = img.stack.map(name => {
    const L = name.toLowerCase(), N = img.sizes[name];
    if (!leaves.letters.includes(L)) return `all ${N} ${name} positions`;
    const all = unique(leaves.rows.map(r => r[L])), start = blockFor(leaves, L, view.pos[name]);
    const end = (all[all.indexOf(start) + 1] ?? N) - 1;
    return end > start ? `${name} ${start + 1}–${end + 1}` : `${name} ${start + 1}`;
  });
  const pooled = spans.some(t => /–|all /.test(t));
  const chans = leaves.letters.includes('c') && view.on.size > 1 ? `averaged over the ${view.on.size} shown channels` : '';
  const text = [spans.length ? `measured over ${spans.join(' and ')}` : '', chans].filter(Boolean).join(', ');
  return text ? `Each tile is ${text}${pooled ? ', not just the plane on show' : ''}.` : '';
}

// ── the controls every widget shows: channels and a position along each stack axis ───────────────────────────────────────

function channelChip(name, colour, on, i, changed, disabled = false) {
  const chip = el('label', 'display:flex;gap:5px;align-items:center;font-size:13px;cursor:pointer');
  const box = Object.assign(el('input', 'accent-color:#1c7ed6'), { type: 'checkbox', checked: on.has(i), disabled });
  box.onchange = () => {
    box.checked ? on.add(i) : on.delete(i);
    if (!on.size) { on.add(i); box.checked = true; return; }            // at least one channel stays on
    changed();
  };
  chip.sync = () => { box.checked = on.has(i); };
  chip.append(box, el('span', `display:inline-block;width:10px;height:10px;border-radius:2px;background:${rgbCss(colour)}`), document.createTextNode(name));
  return chip;
}

function viewBar(img, pin, view, changed, axes = true) {   // `axes` false: channels only   // `view` is the state it edits; `changed` runs after an edit
  const bar = el('div', 'display:flex;flex-wrap:wrap;gap:8px 18px;align-items:flex-start');
  const syncers = [];
  if (img.sizes.C > 1) {
    const rgb = colours(img.sizes.C);
    for (const [i, name] of img.channels.entries()) {
      if (pin.c != null && i !== Math.min(pin.c, img.sizes.C - 1)) continue;
      if (pin.c != null) bar.append(pinBadge(name));
      const chip = channelChip(name, rgb[i], view.on, i, changed, pin.c != null);
      syncers.push(chip.sync);
      bar.append(chip);
    }
  }
  for (const a of axes ? img.stack : []) {
    const values = img.positions[a], N = img.sizes[a], pinned = pin[a.toLowerCase()];
    if (values.length < 2) continue;
    if (pinned != null) {
      bar.append(pinBadge(`${a} ${view.pos[a] + 1} of ${N}${view.pos[a] !== pinned ? ` (the stored plane nearest ${a} ${pinned + 1})` : ''}`));
      continue;
    }
    const s = slider(a, values, view.pos[a], v => { view.pos = placeAt(img, a, v); changed(); }, v => `${v + 1} / ${N}`);
    syncers.push(() => s.set(view.pos[a]));
    bar.append(s);
  }
  bar.sync = () => syncers.forEach(f => f());
  return bar;
}

// Make a widget lay itself out again when its width changes (the side panel opening takes some away).
function onWidth(container, layout) {
  layout();
  if (typeof ResizeObserver === 'undefined') return;
  const watcher = new ResizeObserver(() => { if (!container.isConnected) watcher.disconnect(); else layout(); });
  watcher.observe(container);
}

const MAX_PICTURE = 480;
const LETTERBOX = '#f1f3f5';
const OFFSCREEN = 'content-visibility:auto;contain-intrinsic-size:auto 600px';
const FLEX = 'display:flex;flex-wrap:wrap;gap:20px 28px;align-items:flex-start';
const FINE = 'font-size:12px;color:#868e96;line-height:1.5';

// ── 1. the image ──────────────────────────────────────────────────────────────────────────────

const explorer = {
  id: 'image-explorer',
  label: 'The image',
  shortLabel: 'Image',
  group: 'Summary',
  scope: 'slice',
  info: 'The image as stored in the report, reduced in size. Selected channels are added up in colour. ' +
        'Sliders move along the other axes (Z, time, ...). Side views show the stack cut along the yellow line (XZ) and the cyan line (YZ). ' +
        'The histogram sets which pixel values are displayed; the data itself is not changed. Dots mark close-ups: click one to open it. Hover a point to read its position.',

  requires(schema) { return schema.allCols.includes('slice_views'); },
  async requiresData(ctx) { return ctx.singleImage && (await load(ctx)).slices.length > 0; },
  async overviewMessage(ctx) {
    try {
      const img = await load(ctx);
      const flags = await findFlags(ctx, img);
      return `<strong>${Object.keys(img.sizes).filter(L => img.sizes[L] > 1).map(L => `${L} ${img.sizes[L]}`).join(' × ')}</strong>` +
        (flags.length ? ` · <strong>${flags.length}</strong> flag${flags.length === 1 ? '' : 's'}: ${flags.map(f => f.label.toLowerCase()).join(', ')}` : '');
    } catch { return null; }
  },
  async overviewPlot(container, ctx) {
    const img = await load(ctx);
    const canvas = el('canvas', 'max-width:100%;max-height:200px;display:block;margin:auto');
    if (!paintStored(img, colours(img.sizes.C), canvas, 'xy', initialView(img, pins(ctx)), false)) return false;
    container.appendChild(canvas);
  },

  async render(container, ctx) {
    const img = await load(ctx);
    const pin = share(ctx, img);
    const stats = await wholeImageStats(ctx), leaves = await loadLeaves(ctx);
    const rgb = colours(img.sizes.C), hasDepth = !!img.depth, d = depthOf(img), depth = img.depth, N = img.sizes[img.depth];
    const view = { k: 1, tx: 0, ty: 0 };
    let sites = [];

    const flagBox = el('div', 'display:flex;flex-direction:column;gap:6px;max-width:820px');
    const bar = viewBar(img, pin, store, () => emit('view'));
    const row = el('div', FLEX);
    const root = el('div', `display:flex;flex-direction:column;gap:14px;${OFFSCREEN}`);
    const regions = regionMarks(leaves, img, store);
    root.append(flagBox, bar, row);
    container.appendChild(root);
    findFlags(ctx, img).then(list => flagBox.append(...list.map(flagRow)));

    // side views above and left of the picture, as in an orthogonal-views display
    const stage = el('div', 'display:grid;gap:8px;justify-content:start;align-items:start');
    const main = el('div', `position:relative;overflow:hidden;background:${LETTERBOX};cursor:crosshair`);
    const world = el('div', `position:absolute;left:0;top:0;transform-origin:0 0;box-shadow:${FRAME}`);
    const canvas = el('canvas', 'width:100%;height:100%;display:block');
    const lineX = vline(50), lineY = hline(50);
    const regionLayer = el('div', 'position:absolute;inset:0;pointer-events:none');
    const siteLayer = el('div', 'position:absolute;inset:0;pointer-events:none');
    world.append(canvas, regionLayer, ...(hasDepth ? [lineX, lineY] : []), siteLayer);
    main.append(world);
    const readout = el('div', `${FINE};min-height:34px;color:#495057`);
    const hint = 'Hover the picture to read the position; click a dot to open its close-up.';
    stage.append(main, readout);
    gridCell(main, 2, 2); gridCell(readout, 3, 2);

    const side = {};
    let geo = null;
    if (hasDepth) {
      for (const kind of ['yd', 'xd']) {
        const wrap = el('div', `position:relative;display:flex;${kind === 'xd' ? 'justify-content' : 'align-items'}:center;background:${LETTERBOX}`);
        const c = el('canvas', 'display:block');
        const line = kind === 'xd' ? hline(0) : vline(0);
        const tag = sideTag();
        wrap.append(framed(c, line, tag));
        side[kind] = { wrap, canvas: c, line, tag };
      }
      stage.append(gridCell(side.yd.wrap, 2, 1), gridCell(side.xd.wrap, 1, 2, { alignSelf: 'end' }));
    }
    row.append(stage);
    const rightColumn = el('div', 'display:flex;flex-direction:column;gap:14px;max-width:100%');            // the intensity box, and the report of the plane below it
    if (stats.length) rightColumn.append(histogramPanel(img, stats, rgb, pin.c != null, rafOnce(() => emit('window'))));
    rightColumn.append(regions.panel);
    row.append(rightColumn);

    const layout = () => {
      const avail = container.clientWidth || 900, panelW = stats.length ? 392 : 0;
      row.style.flexWrap = avail >= 760 ? 'nowrap' : 'wrap';              // the intensity controls stay beside the picture while there is room
      const total = Math.min(620, Math.max(260, avail - panelW - 40));
      const longest = Math.max(img.sizes.X, img.sizes.Y), fraction = (r) => (hasDepth ? Math.min(0.45, N * r / longest) : 0);
      const fx = fraction(img.ratio.X), fy = fraction(img.ratio.Y);
      const S = Math.min(MAX_PICTURE, Math.floor((total - (hasDepth ? 8 : 0)) / (1 + fy))), unit = S / longest;
      const W = Math.round(unit * img.sizes.X), H = Math.round(unit * img.sizes.Y);
      geo = { S, W, H, ox: 0, oy: 0, roomX: Math.round(fx * S), roomY: Math.round(fy * S) };
      const tx = Math.max(4, geo.roomX), ty = Math.max(4, geo.roomY);
      stage.style.gridTemplateColumns = hasDepth ? `${ty}px ${W}px` : `${W}px`;
      if (!hasDepth) { gridCell(main, 2, 1); gridCell(readout, 3, 1); }
      Object.assign(main.style, { width: `${W}px`, height: `${H}px` });      // the picture fills its frame, so the side views sit right against it
      Object.assign(world.style, { width: `${W}px`, height: `${H}px` });
      readout.style.maxWidth = `${Math.max(W, 220)}px`;
      if (hasDepth) {
        Object.assign(side.xd.wrap.style, { width: `${W}px`, height: `${tx}px` });
        Object.assign(side.yd.wrap.style, { width: `${ty}px`, height: `${H}px` });
      }
      redraw();
    };

    const paint = (target, kind) => paintStored(img, rgb, target, kind);
    const place = () => {
      world.style.transform = `translate(${geo.ox + view.tx}px,${geo.oy + view.ty}px) scale(${view.k})`;
      lineX.style.width = lineY.style.height = `${1 / view.k}px`;
      canvas.style.imageRendering = geo.W * view.k > canvas.width ? 'pixelated' : 'auto';   // scaled up: hard pixels, never smoothed
      for (const b of siteLayer.children) {      // dots and outlines keep their size on screen while zooming
        if (b.dataset.dot) b.style.transform = `translate(-50%,-50%) scale(${1 / view.k})`;
        else b.style.borderWidth = `${2 / view.k}px`;
      }
      if (!hasDepth || !geo) return;
      const w = windows();
      side.xd.line.style.top = `${100 * (store.pos[depth] + 0.5 - w.xd.from) / w.xd.n}%`;
      side.yd.line.style.left = `${100 * (store.pos[depth] + 0.5 - w.yd.from) / w.yd.n}%`;
    };
    const windows = () => ({
      xd: depthWindow(0, N, store.pos[depth], img.ratio.X, geo.W / img.sizes.X, geo.roomX),
      yd: depthWindow(0, N, store.pos[depth], img.ratio.Y, geo.H / img.sizes.Y, geo.roomY),
    });
    const paintSides = () => {
      const w = windows();
      for (const [kind, along] of [['xd', geo.W], ['yd', geo.H]]) {
        const layers = [...store.on].map(c => img.slices.find(sl => sl.kind === kind && sl.c === c)).filter(Boolean).map(sl => ({ s: sl, rgb: rgb[sl.c] }));
        if (!layers.length) continue;
        paintSide(side[kind].canvas, layers, kind, w[kind], [0, N], along, true);
        fadeEdges(side[kind].canvas, kind, w[kind], 0, N);
        const part = Object.values(cutOff(w[kind], 0, N)).some(Boolean) ? ` · ${depth} ${Math.floor(w[kind].from) + 1}–${Math.ceil(w[kind].from + w[kind].n)} of ${N}` : '';
        side[kind].tag.textContent = `${sideName(kind, depth)} · ${depth} ${kind === 'xd' ? '↓' : '→'}${part}`;
      }
    };
    const drawSites = () => {
      sites = sitesNow(img, d);
      siteLayer.style.opacity = !d.depths.length || d.depths.includes(store.pos[d.axis]) ? 1 : 0.35;
      paintSites(siteLayer, sites, img.sizes.X, img.sizes.Y);
      place();
    };
    const markHover = () => {
      const h = store.hover, site = sites.find(s => s.uid === store.hoverSite);
      const at = h ? `x ${Math.floor(h.x)}, y ${Math.floor(h.y)}${img.stack.map(a => `, ${a.toLowerCase()} ${store.pos[a] + 1}`).join('')}` : '';
      readout.textContent = h ? at + (store.hoverSite != null ? ` · inside a close-up${site?.why ? ` (${site.why})` : ''}` : '') : hint;
      drawSites();
    };
    const redraw = () => {
      paint(canvas, 'xy');
      regions.render([regionLayer]);
      if (hasDepth && geo) paintSides();
      drawSites();
    };
    follow(container, (what) => {
      if (what === 'view' || what === 'window') { bar.sync(); redraw(); }
      else if (what === 'hover') markHover();
      else drawSites();
    });

    // hover and click; the picture is shown at the resolution it was stored at, so there is nothing more to see by zooming
    const pixel = (e) => {
      const r = world.getBoundingClientRect();
      return [Math.floor(img.sizes.X * (e.clientX - r.left) / r.width), Math.floor(img.sizes.Y * (e.clientY - r.top) / r.height), (markers.dots ? DOT_REACH : 0) * img.sizes.X / r.width];
    };
    let last = null;
    const hoverNow = rafOnce(() => {                    // at most once a frame, however fast the mouse moves
      if (!last) return;
      const [px, py, reach] = last;
      if (px < 0 || py < 0 || px >= img.sizes.X || py >= img.sizes.Y) return setHover(null);
      const site = siteAt(sites, px, py, reach);
      main.style.cursor = site ? 'pointer' : 'crosshair';
      setHover({ x: px, y: py }, site?.uid ?? null);
    });
    main.onmousemove = (e) => {
      last = pixel(e);
      hoverNow();
    };
    main.onmouseleave = () => { last = null; setHover(null); };
    main.onclick = (e) => { const [px, py, reach] = pixel(e); const s = siteAt(sites, px, py, reach); if (s) select(s); };
    readout.textContent = hint;

    onWidth(container, layout);
  },
};

// ── 2. the tiles, coloured by a statistic ─────────────────────────────────────────────────────

const tiles = {
  id: 'image-tiles',
  label: 'Tile statistics',
  shortLabel: 'Tiles',
  group: 'Summary',
  scope: 'slice',
  info: 'The image cut into tiles, each coloured by one statistic of its pixels, chosen in the list. Colours are stretched over the range most tiles fall in, so a few extreme tiles do not wash out the rest. ' +
        'Hover a tile to see its values and where it lies in the image. Dots mark close-ups: click one to open it.',

  requires(schema) { return schema.allCols.includes('mean_intensity'); },
  async requiresData(ctx) {
    if (!ctx.singleImage) return false;
    const leaves = await loadLeaves(ctx);
    if (!leaves || metricsOf(leaves, ctx).length === 0) return false;
    const g = gridOf(leaves.rows);
    return g.cols * g.rows > 1;                                                  // one tile says nothing about the image
  },
  async overviewMessage(ctx) {
    try {
      const leaves = await loadLeaves(ctx);
      if (!leaves) return null;
      const g = gridOf(leaves.rows);
      return `<strong>${g.cols} × ${g.rows}</strong> tiles · ${metricsOf(leaves, ctx).length} statistics to colour by`;
    } catch { return null; }
  },
  async overviewPlot(container, ctx) {
    const img = await load(ctx);
    const leaves = await loadLeaves(ctx), [metric] = metricsOf(leaves, ctx);
    if (!metric) return false;
    const canvas = el('canvas', `height:200px;max-width:100%;display:block;margin:auto;image-rendering:pixelated;aspect-ratio:${img.sizes.X} / ${img.sizes.Y}`);
    paintMetric(canvas, tilesNow(leaves, initialView(img, pins(ctx)), img), gridOf(leaves.rows), metric);
    container.appendChild(canvas);
  },

  async render(container, ctx) {
    const img = await load(ctx);
    const pin = pins(ctx), view = initialView(img, pin);           // its own view: nothing here moves the other widgets
    const leaves = await loadLeaves(ctx), metrics = metricsOf(leaves, ctx), geo = tileGeom(leaves, img);
    const rgb = colours(img.sizes.C);
    let metric = metrics[0], hovered = null, found = [];
    share(ctx, img);
    const d = depthOf(img);

    const bar = viewBar(img, pin, view, () => draw());
    const row = el('div', FLEX);
    container.style.cssText += `;display:flex;flex-direction:column;gap:14px;${OFFSCREEN}`;

    const picture = (title) => {
      const box = el('div', 'display:flex;flex-direction:column;gap:6px;flex:0 0 auto');
      const stage = el('div', `position:relative;aspect-ratio:1;background:${LETTERBOX};cursor:crosshair`);
      const wide = img.sizes.X >= img.sizes.Y;
      const inner = el('div', `position:absolute;inset:0;margin:auto;box-shadow:${FRAME};${wide ? `width:100%;height:${100 * img.sizes.Y / img.sizes.X}%` : `height:100%;width:${100 * img.sizes.X / img.sizes.Y}%`}`);
      const canvas = el('canvas', 'width:100%;height:100%;display:block;background:#eee');
      const marker = el('div', 'position:absolute;pointer-events:none;display:none;box-sizing:border-box;border:2px solid #1c7ed6');
      const sites = el('div', 'position:absolute;inset:0;pointer-events:none');
      inner.append(canvas, marker, sites);
      stage.append(inner);
      const caption = el('b', 'font-size:13px', title);
      box.append(caption, stage);
      return { box, stage, canvas, marker, caption, sites };
    };
    const pic = picture('Image'), map = picture('Tiles');

    const info = el('div', 'display:flex;flex-direction:column;gap:10px;flex:1 1 220px;max-width:340px;min-width:200px');
    const choose = dropdown(metrics, metric[0], (key) => { metric = metrics.find(m => m[0] === key); draw(); });
    const what = el('div', 'font-size:13px;color:#495057;line-height:1.5'), scale = el('div'), over = el('div', FINE);
    const pick = el('label', `${LABEL};flex-direction:column;align-items:stretch;gap:4px`);
    choose.style.maxWidth = '100%';
    pick.append('Colour by', choose);
    const readout = el('div', 'font-size:13px;color:#343a40;min-height:40px;line-height:1.5');
    info.append(pick, what, scale, over, readout);
    row.append(pic.box, map.box, info);
    container.append(bar, row);

    const draw = () => {
      paintStored(img, rgb, pic.canvas, 'xy', view);
      const range = paintMetric(map.canvas, tilesNow(leaves, view, img), geo.grid, metric);
      map.caption.textContent = metric[1];
      const hints = describeQualityMetric(metric[0]);
      what.textContent = hints?.desc ?? '';
      scale.replaceChildren(legendBar(hints?.hintDown, hints?.hintUp, range));
      over.textContent = coverage(leaves, img, view);
      mark();
      drawSites();
    };
    const drawSites = () => {                              // the stored close-ups of the plane shown, on both pictures
      found = sitesNow(img, d, view.pos);
      paintSites(pic.sites, found, img.sizes.X, img.sizes.Y);
      paintSites(map.sites, found, geo.grid.cols * geo.tw, geo.grid.rows * geo.th);
    };
    let seen = store.sel;
    follow(container, (what) => {
      const picked = what === 'view' && store.sel !== seen;
      seen = store.sel;
      if (what === 'window') paintStored(img, rgb, pic.canvas, 'xy', view);
      else if (picked && d.axis && view.pos[d.axis] !== store.pos[d.axis]) {      // a newly selected close-up brings its plane along
        view.pos = { ...view.pos, [d.axis]: store.pos[d.axis] };
        bar.sync(); draw();
      } else drawSites();
    });
    const mark = () => {
      const tile = hovered ? tileAtPoint(tilesNow(leaves, view, img), geo, hovered[0], hovered[1]) : null;
      pic.marker.style.display = map.marker.style.display = tile ? 'block' : 'none';
      if (tile) {
        Object.assign(pic.marker.style, { left: `${100 * tile.x / img.sizes.X}%`, top: `${100 * tile.y / img.sizes.Y}%`, width: `${100 * tile.w / img.sizes.X}%`, height: `${100 * tile.h / img.sizes.Y}%` });
        Object.assign(map.marker.style, { left: `${100 * geo.grid.col(tile) / geo.grid.cols}%`, top: `${100 * geo.grid.row(tile) / geo.grid.rows}%`, width: `${100 / geo.grid.cols}%`, height: `${100 / geo.grid.rows}%` });
      }
      readout.replaceChildren(...(tile ? [el('b', '', `tile ${tile.x}–${tile.x + tile.w} × ${tile.y}–${tile.y + tile.h}`),
        el('div', '', `${metric[1].toLowerCase()} ${fmt(tile[metric[0]])}`)] : []));
    };
    const link = (p, toImage) => {                      // hovering either picture marks the same tile in both
      const move = rafOnce(() => mark());
      const siteUnder = (e) => {
        const r = p.canvas.getBoundingClientRect(), [x, y] = toImage((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
        return [x, y, siteAt(found, x, y, (markers.dots ? DOT_REACH : 0) * toImage(1, 0)[0] / r.width)];
      };
      p.stage.onmousemove = (e) => {
        const [x, y, site] = siteUnder(e);
        hovered = [x, y];
        p.stage.style.cursor = site ? 'pointer' : 'crosshair';
        if ((site?.uid ?? null) !== store.hoverSite) setHover(null, site?.uid ?? null);
        move();
      };
      p.stage.onmouseleave = () => { hovered = null; if (store.hoverSite != null) setHover(null); mark(); };
      p.stage.onclick = (e) => { const site = siteUnder(e)[2]; if (site) select(site); };      // a close-up opens in the side panel
    };
    link(pic, (u, v) => [u * img.sizes.X, v * img.sizes.Y]);
    link(map, (u, v) => [u * geo.grid.cols * geo.tw, v * geo.grid.rows * geo.th]);
    onWidth(container, () => {
      const w = Math.round(Math.min(300, Math.max(180, ((container.clientWidth || 900) - 300) / 2)));
      pic.box.style.width = map.box.style.width = `${w}px`;
    });
    draw();
  },
};

// ── 3. every stored close-up, side by side ────────────────────────────────────────────────────
// Laid out like the thumbnail gallery of a dataset: bordered squares, a name on hover, a click to inspect (here in the side panel).

const GREY = '#868e96';
const outline = (uid) => (uid === store.sel ? '#fcc419' : uid === store.hoverSite ? '#4dabf7' : GREY);   // the colours the pictures outline a close-up in
const DOT_REACH = 10;                      // screen pixels around a dot that still count as on it
const SPRITE = 96, BORDER = 2, GAP = 4;
const OVERVIEW = { sprite: 60, columns: 4, rows: 2 };      // the small gallery on the overview: its last square says how many more there are

const closeups = {
  id: 'image-closeups',
  label: 'Close-ups',
  shortLabel: 'Close-ups',
  group: 'Summary',
  scope: 'slice',
  info: 'Crops of the image at its original resolution: no pixels are averaged or dropped. Next to each, the whole tile it was cut from, reduced, with a box where the crop is. ' +
        'They are cut where the image is most telling: the most detailed (strongest edges), smoothest, noisiest and highest-contrast areas, a typical one, and others that differ from these. Empty background is left out. ' +
        'Sort by a statistic of the crop. Click one to compare its statistics with the whole image.',

  requires(schema) { return schema.allCols.includes('slice_views'); },
  async requiresData(ctx) { return ctx.singleImage && (await load(ctx)).slices.some(s => s.kind === 'crop'); },
  async overviewMessage(ctx) {
    try {
      const img = await load(ctx), d = depthOf(img), n = closeupList(img, [...initialView(img, pins(ctx)).on]).length;
      const at = d.depths.length;
      return `<strong>${n}</strong> close-ups${at > 1 ? ` across ${at} ${d.name} positions` : ''}`;
    } catch { return null; }
  },
  async overviewPlot(container, ctx) {
    const img = await load(ctx), items = closeupList(img, [...initialView(img, pins(ctx)).on]);
    if (!items.length) return false;
    const shown = [...items].sort((a, b) => a.site.rank - b.site.rank || a.site.depth - b.site.depth).slice(0, OVERVIEW.columns * OVERVIEW.rows);
    const canvas = galleryCanvas(img, shown, OVERVIEW.sprite, undefined, OVERVIEW.columns);
    canvas.style.cssText += ';width:100%;margin:auto';
    const more = items.length - shown.length;
    if (more > 0) {                                  // the last square says how many are not shown
      const { sprite, columns, rows } = OVERVIEW, g = canvas.getContext('2d'), cell = sprite + 2 * BORDER + GAP, x = (columns - 1) * cell, y = (rows - 1) * cell;
      g.fillStyle = 'rgba(33,37,41,.72)'; g.fillRect(x + BORDER, y + BORDER, sprite, sprite);
      g.fillStyle = '#fff'; g.font = '600 16px system-ui,sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(`+${more + 1}`, x + BORDER + sprite / 2, y + BORDER + sprite / 2);
    }
    container.appendChild(canvas);
  },

  async render(container, ctx) {
    const img = await load(ctx);
    const d = depthOf(img), pin = share(ctx, img);
    let all = closeupList(img, [...store.on]);                     // the shown channels' close-ups: one channel picked, one channel in each square
    container.style.cssText += `;${OFFSCREEN}`;
    const statOf = (it, key) => { const m = mean(it.layers.map(l => l.s.stats?.[key]).filter(Number.isFinite)); return Number.isFinite(m) ? m : null; };
    const keys = [['rank', 'Pick order', (it) => it.site.rank],
                  ...(d.axis ? [['depth', `${d.name} position`, (it) => it.site.depth]] : []),
                  ...STAT_COLUMNS.filter(k => all.some(it => statOf(it, k) != null)).map(k => [k, ctx.plot.niceName(k), (it) => statOf(it, k)])];
    const hasTiles = all.some(it => it.layers[0].s.tile);
    const state = { sort: 'rank', dir: 'asc', show: hasTiles ? 'both' : 'crop' };

    const controls = el('div', 'display:flex;align-items:center;gap:12px;margin-bottom:16px;flex-wrap:wrap');
    const label = (text) => el('span', 'white-space:nowrap;font-weight:500;font-size:14px', text);
    const box = el('div', 'position:relative');
    const tip = el('div', 'position:absolute;display:none;pointer-events:none;z-index:10;background:rgba(0,0,0,.85);color:#fff;padding:5px 8px;border-radius:6px;font-size:12px;white-space:nowrap');
    let items = [], canvas = null;

    const sortKey = () => keys.find(k => k[0] === state.sort);
    const sorted = () => {
      const value = sortKey()[2], sign = state.dir === 'desc' ? -1 : 1;
      return [...all].sort((a, b) => sign * ((value(a) ?? Infinity) - (value(b) ?? Infinity)));
    };
    const draw = () => {
      items = sorted();
      canvas?.remove();
      canvas = el('canvas', 'max-width:100%;display:block');
      drawCards(canvas, img, items, SPRITE, outline, state.show);
      canvas.style.cursor = 'pointer';
      canvas.onmousemove = (e) => {
        const it = at(e);
        if ((it?.site.uid ?? null) !== store.hoverSite) setHover(null, it?.site.uid ?? null);
        if (!it) { tip.style.display = 'none'; return; }
        const key = sortKey(), v = key[2](it);
        tip.textContent = [it.site.why || `close-up ${it.site.rank + 1}`, d.axis ? `${d.name} ${it.site.depth + 1}` : '', state.sort !== 'rank' && state.sort !== 'depth' && v != null ? `${key[1].toLowerCase()} ${fmt(v)}` : ''].filter(Boolean).join(' · ');
        const b = box.getBoundingClientRect();
        Object.assign(tip.style, { display: 'block', left: `${e.clientX - b.left + 12}px`, top: `${e.clientY - b.top + 14}px` });
      };
      canvas.onmouseleave = () => { tip.style.display = 'none'; if (store.hoverSite != null) setHover(null); };
      canvas.onclick = (e) => { const it = at(e); if (it) select(it.site); };
      box.prepend(canvas);
    };
    const at = (e) => {
      const r = canvas.getBoundingClientRect(), px = (e.clientX - r.left) * canvas.width / r.width, py = (e.clientY - r.top) * canvas.height / r.height;
      const col = Math.floor(px / canvas.cellW), row = Math.floor(py / canvas.cellH), i = row * canvas.perRow + col;
      return px - col * canvas.cellW < canvas.cellW - GAP && py - row * canvas.cellH < canvas.cellH - GAP && col >= 0 && i >= 0 && i < items.length ? items[i] : null;
    };

    controls.append(label('Sort by:'), dropdown(keys.map(k => [k[0], k[1]]), state.sort, (v) => { state.sort = v; draw(); }),
                    dropdown([['asc', 'Ascending'], ['desc', 'Descending']], state.dir, (v) => { state.dir = v; draw(); }),
                    ...(hasTiles ? [label('Show:'), dropdown([['both', 'Whole tile and close-up'], ['tile', 'Whole tile'], ['crop', 'Close-up']], state.show, (v) => { state.show = v; draw(); })] : []));
    box.append(tip);
    const bar = viewBar(img, pin, store, () => emit('view'), false);
    container.append(...(bar.children.length ? [bar] : []), controls, box);
    draw();
    follow(container, (what) => {
      if (what !== 'view') return drawCards(canvas, img, items, SPRITE, outline, state.show);
      bar.sync();
      all = closeupList(img, [...store.on]);
      draw();
    });
  },
};

function galleryCanvas(img, items, sprite, outline, perRow) {
  const canvas = el('canvas', 'max-width:100%;display:block;image-rendering:pixelated');
  drawGallery(canvas, img, items, sprite, outline, perRow);
  return canvas;
}

function drawGallery(canvas, img, items, sprite, outline = () => GREY, columns = Math.floor(900 / (sprite + 2 * BORDER + GAP))) {
  const cell = sprite + 2 * BORDER + GAP, perRow = Math.max(1, Math.min(items.length, columns));
  Object.assign(canvas, { perRow, cellW: cell, cellH: cell });
  canvas.width = perRow * cell; canvas.height = Math.ceil(items.length / perRow) * cell;
  const g = canvas.getContext('2d'), tile = el('canvas');
  g.clearRect(0, 0, canvas.width, canvas.height);
  items.forEach((it, i) => {
    const x = (i % perRow) * cell, y = Math.floor(i / perRow) * cell;
    g.fillStyle = outline(it.site.uid);
    g.fillRect(x, y, cell - GAP, cell - GAP);
    paintSite(tile, it.layers, 1);
    g.imageSmoothingEnabled = false;
    g.drawImage(tile, x + BORDER, y + BORDER, sprite, sprite);
  });
}

// The explorer's cards: a rounded card per close-up with its reason underneath. It holds the crop at full resolution, the whole tile it was cut
// from, or both side by side at the same size, with a box on the tile where the crop was cut.
const CARD = { pad: 8, label: 20, between: 6 };
function cardSize(sprite, show, anyTile) {
  const pair = show === 'both' && anyTile, { pad, label, between } = CARD;
  const w = pair ? 2 * sprite + between : sprite, h = sprite;
  return { w, h, cellW: Math.ceil(w + 2 * pad + GAP), cellH: Math.ceil(h + 2 * pad + label + GAP), pair };
}

function drawCards(canvas, img, items, sprite, outline, show, columns = 900) {
  const { w, h, cellW, cellH, pair } = cardSize(sprite, show, items.some(it => it.layers[0].s.tile));
  const perRow = Math.max(1, Math.min(items.length, Math.floor(columns / cellW))), { pad, label, between } = CARD;
  Object.assign(canvas, { perRow, cellW, cellH });
  canvas.width = perRow * cellW; canvas.height = Math.ceil(items.length / perRow) * cellH;
  const g = canvas.getContext('2d'), scratch = el('canvas');
  g.clearRect(0, 0, canvas.width, canvas.height);
  const draw = (layers, x, y) => { paintSite(scratch, layers, 1); g.imageSmoothingEnabled = false; g.drawImage(scratch, x, y, sprite, sprite); };
  items.forEach((it, i) => {
    const X = (i % perRow) * cellW, Y = Math.floor(i / perRow) * cellH, s0 = it.layers[0].s, mark = outline(it.site.uid), picked = mark !== GREY;
    g.save();
    g.beginPath(); g.roundRect(X + 1, Y + 1, cellW - GAP - 2, cellH - GAP - 2, 8);
    g.fillStyle = '#fff'; g.fill();
    g.lineWidth = picked ? 3 : 1; g.strokeStyle = picked ? mark : '#dee2e6'; g.stroke();
    g.restore();
    const x = X + pad, y = Y + pad, hasTile = !!s0.tile, kind = hasTile ? show : 'crop';
    if (kind === 'both') {
      const f = sprite / s0.size, c = s0.cropAt;
      draw(tileLayers(it.layers), x, y);
      if (c) { g.strokeStyle = '#fab005'; g.lineWidth = 2; g.strokeRect(x + c.x * f + 1, y + c.y * f + 1, Math.max(3, c.size * f - 2), Math.max(3, c.size * f - 2)); }
      draw(it.layers, x + sprite + between, y);
    } else draw(kind === 'tile' ? tileLayers(it.layers) : it.layers, x + (w - sprite) / 2, y + (h - sprite) / 2);
    g.fillStyle = '#868e96'; g.font = '11px system-ui,sans-serif'; g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText(it.site.why || `close-up ${it.site.rank + 1}`, x, Y + cellH - GAP - label / 2 - 1, cellW - 2 * pad);
  });
}

// ── the selected close-up, in the report's side panel ─────────────────────────────────────────

const reason = (site) => el('span', 'display:inline-block;font-size:11px;padding:1px 7px;border-radius:10px;background:#e7f5ff;color:#1864ab', site.why);

let panelOn = null;                        // the drawer's channels: the explorer's at first, then its own

// One of the report's statistics for the close-up, against the same statistic of the whole image (the tick). The track runs over
// every close-up and the whole image.

function statCard(name, value, whole, peers) {
  const all = [...peers, whole].filter(Number.isFinite), lo = Math.min(...all), hi = Math.max(...all), span = hi - lo || 1;
  const at = (v) => (hi === lo ? 50 : 100 * Math.max(0, Math.min(1, (v - lo) / span))).toFixed(1);
  const card = el('div', 'padding:8px 10px;border-radius:10px;border:1px solid rgba(128,128,128,.22)');
  card.title = `${name} of the close-up (dot) and of the whole image (tick)`;
  card.innerHTML =
    `<div style="display:flex;justify-content:space-between;gap:8px;align-items:baseline"><span style="font-size:12px">${name}</span>` +
    `<span style="font:600 13px ui-monospace,monospace">${fmt(value)}</span></div>` +
    '<div style="position:relative;height:4px;border-radius:2px;background:rgba(128,128,128,.25);margin:8px 0 6px">' +
    (Number.isFinite(whole) ? `<span style="position:absolute;top:-2px;left:${at(whole)}%;width:2px;height:8px;background:#868e96;transform:translateX(-50%)"></span>` : '') +
    `<i style="position:absolute;top:-3px;left:${at(value)}%;width:9px;height:9px;border-radius:50%;background:#1c7ed6;transform:translateX(-50%);box-shadow:0 0 0 2px #fff"></i></div>` +
    `<div style="display:flex;justify-content:space-between;font:9px ui-monospace,monospace;color:#868e96">${hi === lo ? `<span style="margin:auto">${fmt(lo)}</span>` : `<span>${fmt(lo)}</span><span>${fmt(hi)}</span>`}</div>` +
    `<div style="font:10px ui-monospace,monospace;color:#868e96;margin-top:3px">whole image ${fmt(whole)}</div>`;
  return card;
}

// The drawer: all close-ups in one list; its channel boxes decide which channels the picture, side views and statistics show.
function buildPanel(body, img) {
  const on = pins(store.ctx).c != null ? store.on : (panelOn ??= new Set(store.on));
  const list = closeupList(img, [...on]);
  if (!list.length) { body.textContent = 'No close-ups stored.'; return 'Close-up'; }
  if (!list.some(e => e.site.uid === store.sel)) { store.sel = list[0].site.uid; queueMicrotask(() => emit('select')); }
  const chosen = list.find(e => e.site.uid === store.sel), index = list.indexOf(chosen), site = chosen.site, s0 = chosen.layers[0].s;
  const profiles = img.depth ? cropProfiles(img, s0, [...on]) : null;
  const withProfiles = profiles?.xd.length && profiles.yd.length;
  const avail = (body.clientWidth || 400) - 8, zoom = Math.max(1, withProfiles ? (avail - 6) / (1.5 * s0.w) : avail / s0.w);   // the picture fills the drawer

  const step = (dlt) => select(list[(index + dlt + list.length) % list.length].site);
  const header = el('span', 'display:flex;gap:8px;align-items:center');                 // in the drawer's title: which close-up, and the way to the others
  header.append(`Close-up ${index + 1} of ${list.length}`,
                Object.assign(el('button', BTN, '‹'), { onclick: () => step(-1), title: 'Previous close-up' }),
                Object.assign(el('button', BTN, '›'), { onclick: () => step(1), title: 'Next close-up' }));

  const channelRow = el('div', 'display:flex;flex-wrap:wrap;gap:4px 14px');
  const channelsListed = img.sizes.C > 1 && on !== store.on;       // the boxes already name the channels
  if (channelsListed) {
    const rgb = colours(img.sizes.C);
    channelRow.append(...img.channels.map((name, i) => channelChip(name, rgb[i], on, i, () => showPanel())));
  }

  const scaled = 'display:block;width:100%;height:auto;background:#111';       // all three pictures shrink together if the drawer is narrower than measured
  const big = el('canvas', `${scaled};image-rendering:pixelated`);
  paintSite(big, chosen.layers, zoom);
  const picture = el('div', 'display:grid;gap:6px;align-items:start');
  Object.assign(picture.style, { gridTemplateColumns: '1fr', maxWidth: `${big.width}px` });
  picture.append(gridCell(framed(big, ...(withProfiles ? [vline(50), hline(50)] : [])), 2, 2));
  if (withProfiles) {
    const { d0, d1 } = profiles.xd[0].s, room = Math.round(0.5 * s0.w * zoom), here = s0.pos[img.depth];
    const xd = el('canvas', scaled), yd = el('canvas', scaled);
    const wx = depthWindow(d0, d1, here, img.ratio.X, zoom, room), wy = depthWindow(d0, d1, here, img.ratio.Y, zoom, room);
    paintSide(xd, profiles.xd, 'xd', wx, [d0, d1], s0.w * zoom, false); fadeEdges(xd, 'xd', wx, d0, d1);
    paintSide(yd, profiles.yd, 'yd', wy, [d0, d1], s0.w * zoom, false); fadeEdges(yd, 'yd', wy, d0, d1);
    Object.assign(picture.style, { gridTemplateColumns: `${yd.width}fr ${big.width}fr`, maxWidth: `${yd.width + big.width + 6}px` });
    picture.append(gridCell(framed(yd, vline(100 * (here + 0.5 - wy.from) / wy.n), sideTag(`${sideName('yd', img.depth)} · ${img.depth} →`)), 2, 1),
                   gridCell(framed(xd, hline(100 * (here + 0.5 - wx.from) / wx.n), sideTag(`${sideName('xd', img.depth)} · ${img.depth} ↓`)), 1, 2, { alignSelf: 'end' }));
  }

  const where = [...img.stack.map(a => `${a} ${s0.pos[a] + 1}${withProfiles && a === img.depth ? ` (profile ${a} ${profiles.xd[0].s.d0 + 1}–${profiles.xd[0].s.d1})` : ''}`),
                 img.sizes.C > 1 && !channelsListed ? chosen.layers.map(l => img.channels[l.s.c]).join(' + ') : '', `x ${site.x}–${site.x + site.size}`, `y ${site.y}–${site.y + site.size}`].filter(Boolean);
  const place = el('div', 'display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center;font-size:12px;color:#495057;line-height:1.4');
  place.append(...(site.why ? [reason(site)] : []), `Location: ${where.join(' · ')}`);
  const paired = s0.tile && s0.cropAt && !withProfiles;       // tile and crop as one figure; with side views the crop needs the room
  const shot = el('div', 'display:flex;flex-direction:column;gap:4px');
  shot.append(paired ? pairFigure(chosen.layers, big) : picture, ...(s0.cropAt ? [el('div', FINE, paired ? pairCaption(site, s0) : cropCaption(site, s0))] : []));   // a whole tile needs no caption
  const parts = [...(channelRow.children.length ? [channelRow] : []), place, shot, ...(s0.tile && !paired ? [tileFigure(chosen.layers, avail)] : [])];

  // the report's statistics of the shown channels' close-ups, each against the same channel of the whole image
  for (const layer of chosen.layers.filter(l => l.s.stats)) {
    const c = layer.s.c, whole = store.stats?.find(r => r.c === c) ?? {};
    const head = el('div', 'font:600 10.5px ui-monospace,monospace;letter-spacing:.09em;text-transform:uppercase;color:#898781;margin-bottom:8px',
                    `This tile · whole image${img.sizes.C > 1 ? ` · ${img.channels[c]}` : ''}`);
    const cards = el('div', 'display:grid;grid-template-columns:1fr 1fr;gap:8px');
    for (const key of STAT_COLUMNS) {
      const value = layer.s.stats[key];
      if (!Number.isFinite(value)) continue;
      cards.append(statCard(store.ctx.plot.niceName(key), value, whole[key], list.map(e => e.layers.find(l => l.s.c === c)?.s.stats?.[key])));
    }
    const wrap = el('div', 'border-top:1px solid #e9ecef;padding-top:14px'); wrap.append(head, cards); parts.push(wrap);
  }

  body.style.gap = '12px';                  // the drawer's own spacing is for roomier panels
  body.append(...parts);
  return header;
}

// ── tile data ──

async function fetchLeaves(ctx) {
  const { q } = ctx.sql;
  const letters = ctx.schema.dimCols.map(c => c.slice(4));
  const where = ctx.sql.dimSubsetWhere({ split: new Set(letters) }).join(' AND ');
  const metrics = STAT_COLUMNS.filter(m => ctx.schema.allCols.includes(m));
  const rows = await ctx.queryRows(`
    SELECT ${letters.map(l => `${q('dim_' + l)} AS ${l}`).join(', ')}, "size_X" AS w, "size_Y" AS h
           ${metrics.map(m => `, ${q(m)} AS ${m}`).join('')}
    FROM pp_all WHERE ${where}`);
  return { rows: rows.map(numeric), letters, metrics };
}

function gridOf(rows) {
  const xs = unique(rows.map(r => r.x)), ys = unique(rows.map(r => r.y));
  return { cols: xs.length, rows: ys.length, col: t => xs.indexOf(t.x), row: t => ys.indexOf(t.y) };
}

function paintMetric(canvas, tiles, grid, [metric, , log]) {
  canvas.width = grid.cols; canvas.height = grid.rows;
  const g = canvas.getContext('2d');
  const f = (v) => (log ? Math.log10(Math.max(v, 1e-9)) : v);
  const sorted = tiles.map(t => t[metric]).filter(Number.isFinite).map(f).sort((a, b) => a - b);
  g.fillStyle = '#eee'; g.fillRect(0, 0, grid.cols, grid.rows);
  if (!sorted.length) return null;
  const lo = pct(sorted, 0.05), hi = Math.max(pct(sorted, 0.95), lo + 1e-9);
  const back = (v) => (log ? 10 ** v : v);
  for (const t of tiles) {
    if (!Number.isFinite(t[metric])) continue;
    const u = Math.max(0, Math.min(1, (f(t[metric]) - lo) / (hi - lo))) * (WARM.length - 1);
    const i = Math.min(WARM.length - 2, Math.floor(u)), k = u - i;
    g.fillStyle = rgbCss(WARM[i].map((c, j) => Math.round(c + k * (WARM[i + 1][j] - c))));
    g.fillRect(grid.col(t), grid.row(t), 1, 1);
  }
  return { lo: back(lo), hi: back(hi) };
}

// ── native-resolution crops (slice-views processor) ───────────────────────────────────────────

function cropSites(img, axis, depth) {
  const byK = new Map();
  for (const s of img.slices) if (s.kind === 'crop' && (axis == null || s.pos[axis] === depth) && !byK.has(s.k)) byK.set(s.k, { k: s.k, uid: `${s.k}@${depth}`, depth, x: s.x, y: s.y, size: s.size, why: s.why ?? '', rank: s.rank ?? s.k });
  return [...byK.values()];
}

// The stored crop of one site per channel, at the stored depth closest to the one asked for.
function cropLayers(img, k, depth, channels) {
  const rgb = colours(img.sizes.C), at = (s) => (img.cropAxis ? s.pos[img.cropAxis] : 0);
  return channels.map(c => {
    const all = img.slices.filter(s => s.kind === 'crop' && s.c === c && s.k === k);
    if (!all.length) return null;
    const best = nearest(unique(all.map(at)), depth ?? 0);
    return { s: all.find(s => at(s) === best), rgb: rgb[c] };
  }).filter(Boolean);
}

// The side views through the middle of a crop, a few positions either side of its depth, one per channel.
function cropProfiles(img, crop, channels) {
  const rgb = colours(img.sizes.C);
  const of = (kind) => channels.map(c => ({ s: img.slices.find(s => s.kind === kind && s.c === c && s.k === crop.k && samePlace(s.pos, crop.pos)), rgb: rgb[c] })).filter(l => l.s);
  return { xd: of('crop_xd'), yd: of('crop_yd') };
}

// What the crop shows of the tile, by the reason the tile was picked.
const CROP_OF = { 'most detail': 'the most detailed part', smoothest: 'the smoothest part', 'most contrast': 'the part with most contrast', typical: 'the most typical part', noisiest: 'the noisiest part' };
const cropOf = (site) => CROP_OF[site.why] ?? 'the most unusual part';
function cropCaption(site, s) {
  return `A ${s.w} px piece of the tile at full resolution: ${cropOf(site)}.`;
}

// The whole tile and its crop at the same size, overlapping a little, the crop on top; two lines run from the box in the tile to the crop's corners.
const PAIR = { size: 54, shift: 20, width: 100, height: 74 };
function pairFigure(layers, big) {
  const s0 = layers[0].s, { size, shift, width, height } = PAIR, at = width - size;
  const tile = el('canvas', 'display:block;width:100%;height:auto;image-rendering:pixelated');
  paintSite(tile, tileLayers(layers), Math.max(1, 200 / s0.tile.width));
  const place = (x, y) => `position:absolute;left:${100 * x / width}%;top:${100 * y / height}%;width:${100 * size / width}%;`;
  const back = el('div', `${place(0, 0)}line-height:0;box-shadow:${FRAME}`), front = el('div', `${place(at, shift)}line-height:0;box-shadow:0 2px 10px rgba(0,0,0,.35),0 0 0 2px #fab005;z-index:2`);
  const f = size / s0.size, c = s0.cropAt, bx = c.x * f, by = c.y * f, bw = c.size * f;
  const box = el('div', `position:absolute;box-sizing:border-box;border:2px solid #fab005;pointer-events:none;left:${100 * c.x / s0.size}%;top:${100 * c.y / s0.size}%;width:${100 * c.size / s0.size}%;height:${100 * c.size / s0.size}%`);
  back.append(tile, box); front.append(big);
  const line = (x1, y1, x2, y2) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
  const lines = el('div', 'position:absolute;inset:0;pointer-events:none;z-index:1');
  lines.innerHTML = `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" style="width:100%;height:100%;overflow:visible" stroke="#fab005" stroke-width="1.2" vector-effect="non-scaling-stroke" fill="none">` +
    `${line(bx + bw, by, width, shift)}${line(bx, by + bw, at, shift + size)}</svg>`;
  lines.querySelectorAll('line').forEach(l => l.setAttribute('vector-effect', 'non-scaling-stroke'));
  const fig = el('div', `position:relative;width:100%;aspect-ratio:${width} / ${height}`);
  fig.append(back, lines, front);
  return fig;
}

function pairCaption(site, s) {
  return `Left: the whole tile (${s.size} px across${s.tile.width < s.size ? `, shown at ${s.tile.width}` : ''}); the statistics below cover all of it. Right: ${s.w} px of it at full resolution — ${cropOf(site)} — cut where the box is.`;
}

const tileLayers = (layers) => layers.map(l => ({ s: l.s.tileSlice ??= { bitmap: l.s.tile, c: l.s.c, w: l.s.tile.width, h: l.s.tile.height }, rgb: l.rgb }));

// The whole tile, reduced, with a box where the crop was cut. The statistics below are of this whole tile.
function tileFigure(layers, avail) {
  const s0 = layers[0].s, t = s0.tile, zoom = Math.max(1, Math.min(avail, 260) / t.width);
  const canvas = el('canvas', 'display:block;width:100%;height:auto;image-rendering:pixelated');
  paintSite(canvas, tileLayers(layers), zoom);
  const frac = (v) => `${100 * v / s0.size}%`;
  const box = el('div', `position:absolute;box-sizing:border-box;border:2px solid #fab005;pointer-events:none;left:${frac(s0.cropAt.x)};top:${frac(s0.cropAt.y)};width:${frac(s0.cropAt.size)};height:${frac(s0.cropAt.size)}`);
  const fig = el('div', 'display:flex;gap:14px;align-items:flex-start');
  const thumb = el('div', 'flex:0 0 38%;max-width:200px');
  thumb.append(framed(canvas, box));
  const note = el('div', FINE);
  note.append(el('b', 'color:#495057;display:block', 'Whole tile'),
              `${s0.size} px across${t.width < s0.size ? `, shown at ${t.width}` : ''}. The box marks the close-up. The statistics below cover this whole tile.`);
  fig.append(thumb, note);
  return fig;
}

function paintSite(canvas, layers, zoom) {
  canvas.width = layers[0].s.w * zoom; canvas.height = layers[0].s.h * zoom;
  composite(canvas, layers.map(({ s, rgb }) => ({
    rgb, draw: (g) => { g.imageSmoothingEnabled = false; g.drawImage(shade(s), 0, 0, s.w, s.h, 0, 0, canvas.width, canvas.height); },
  })));
}

function dropdown(options, value, onPick) {          // options: [[key, label]]
  const node = el('select', SELECT);
  node.append(...options.map(([key, label]) => Object.assign(el('option', '', label), { value: key, selected: key === value })));
  node.onchange = () => onPick(node.value);
  return node;
}

function segmented(options, current, onPick) {         // options: [[key, label, hint]]
  const row = el('span', 'display:inline-flex;padding:2px;gap:2px;background:#f1f3f5;border-radius:8px');
  const buttons = options.map(([key, label, hint]) => {
    const b = el('button', 'font:inherit;font-size:13px;padding:4px 12px;border:0;border-radius:6px;cursor:pointer;transition:background .12s', label);
    b.title = hint ?? '';
    b.onclick = () => { onPick(key); show(key); };
    return [key, b];
  });
  const show = (cur) => {
    for (const [key, b] of buttons) Object.assign(b.style, key === cur
      ? { background: '#fff', color: '#1864ab', fontWeight: '600', boxShadow: '0 1px 2px rgba(0,0,0,.18)' }
      : { background: 'transparent', color: '#495057', fontWeight: '400', boxShadow: 'none' });
  };
  show(current);
  row.append(...buttons.map(([, b]) => b));
  return row;
}

const legendNumber = (v) => (!Number.isFinite(v) ? '' : Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(1) : String(+v.toPrecision(3)));

const legendBar = (low, high, range) => {
  const box = el('div', 'margin-top:6px');
  box.append(el('div', `height:8px;border-radius:2px;background:linear-gradient(to right,${WARM.map(rgbCss).join(',')})`));
  if (range) {
    const ends = el('div', 'display:flex;justify-content:space-between;font-size:12px;color:#495057;margin-top:2px');
    ends.append(el('span', '', legendNumber(range.lo)), el('span', '', legendNumber(range.hi)));
    box.append(ends);
  }
  if (low && high) {
    const meaning = el('div', 'font-size:12px;color:#495057;line-height:1.5;margin-top:6px');
    meaning.append(el('div', '', `Low: ${low}`), el('div', '', `High: ${high}`));
    box.append(meaning);
  }
  return box;
};

const NOTE = 'background:#fff9db;border-left:3px solid #f59f00;padding:6px 10px;font-size:13px;line-height:1.5';

function flagRow(f) {
  const row = el('div', NOTE);
  row.append(el('b', '', `${f.label}: `), document.createTextNode(f.text));
  return row;
}

async function findFlags(ctx, img) {
  const found = await Promise.all([exposureNotes(ctx, img), stackNotes(ctx, img), regionNotes(ctx, img)].map(p => Promise.resolve(p).catch(() => [])));
  return found.flat();
}

// ── flags: what stands out ────────────────────────────────────────────────────────────────────────

// Planes that differ from their own neighbours (not from the whole stack, so slow drifts and gradients pass).
function oddPlanes(values, minRel = 0.3) {            // [{ i, value, typical }]
  const near = (i) => median(values.slice(Math.max(0, i - 3), i + 4).filter((v, k) => Number.isFinite(v) && Math.max(0, i - 3) + k !== i));
  const typical = values.map((_, i) => near(i));
  const resid = values.map((v, i) => v - typical[i]);
  const finite = resid.filter(Number.isFinite);
  const mad = median(finite.map(r => Math.abs(r - median(finite)))) * 1.4826;
  return values.map((value, i) => ({ i, value, typical: typical[i], z: mad > 0 ? resid[i] / mad : 0 }))
    .filter(o => {            // a spike: well away from the plane before AND the plane after, on the same side
      const before = values[o.i - 1], after = values[o.i + 1];
      if (!Number.isFinite(o.value) || !Number.isFinite(before) || !Number.isFinite(after) || Math.abs(o.z) < 5 || !(Math.abs(o.typical) > 0)) return false;
      const up = o.value - before, down = o.value - after;
      return up * down > 0 && Math.min(Math.abs(up), Math.abs(down)) / Math.abs(o.typical) >= minRel;
    });
}

async function planeProfile(ctx, L, metric) {              // one array per channel
  const { q } = ctx.sql;
  const hasC = ctx.schema.dimCols.includes('dim_c') && L !== 'c';
  const where = ctx.sql.dimSubsetWhere({ split: new Set(hasC ? [L, 'c'] : [L]) }).join(' AND ');
  const rows = await ctx.queryRows(`SELECT ${hasC ? '"dim_c" AS c,' : ''} ${q('dim_' + L)} AS i, ${q(metric)} AS v FROM pp_all WHERE ${where} ORDER BY 1, ${hasC ? 2 : 1}`);
  const byC = new Map();
  for (const r of rows) {
    const c = hasC ? num(r.c) : 0;
    byC.set(c, [...(byC.get(c) ?? []), { i: num(r.i), v: r.v == null ? NaN : Number(r.v) }]);
  }
  return byC;
}

const channelStats = perFile((ctx) => fetchChannelStats(ctx));

async function fetchChannelStats(ctx) {
  const hasC = ctx.schema.dimCols.includes('dim_c');
  const where = ctx.sql.dimSubsetWhere({ split: new Set(hasC ? ['c'] : []) }).join(' AND ');
  const cols = ['histogram_counts', 'histogram_min', 'histogram_max', ...STAT_COLUMNS].filter(c => ctx.schema.allCols.includes(c));
  const rows = await ctx.queryRows(`SELECT ${hasC ? '"dim_c" AS c,' : '0 AS c,'} ${cols.map(c => `${ctx.sql.q(c)} AS ${c}`).join(', ')} FROM pp_all WHERE ${where}`);
  return rows.map(r => ({ ...numeric(r), counts: r.histogram_counts ? Array.from(r.histogram_counts, Number) : null }))
    .filter(r => Number.isFinite(r.c)).sort((a, b) => a.c - b.c);
}

const fmt = (v) => (!Number.isFinite(v) ? '–' : Number.isInteger(v) || Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en') : v.toPrecision(3));

const WINDOW_SPAN = Math.log(1 / 0.03);          // contrast: the window narrows to 3 % of the stored range at the top of the slider

// The values of the image as the histogram widget draws them (counts over the populated range), with min and max, and the range
// shown: drag the two handles, or use brightness and contrast. One channel at a time.
function histogramPanel(img, stats, rgb, pinned, onChange) {
  const W = 340, H = 100;
  const box = el('div', `display:flex;flex-direction:column;gap:8px;width:${W + 26}px;max-width:100%;padding:10px 12px;border:1px solid #dee2e6;border-radius:8px;background:#fff`);
  const head = el('div', 'display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:space-between');
  head.append(el('b', 'font-size:14px', 'Intensity'));
  let c = (stats.find(r => store.on.has(r.c)) ?? stats[0]).c, log = false, byType = false;
  const typeRange = store.ctx.plot.dtypeRange(img.dtype) ?? undefined;
  const stored = (ch) => img.slices.find(sl => sl.kind === 'xy' && sl.c === ch);
  const canvas = el('canvas', `display:block;width:${W}px;height:${H}px;background:#f8f9fa;box-shadow:${FRAME}`);
  canvas.width = W * 2; canvas.height = H * 2;                      // sharp on dense screens
  const handle = () => el('div', 'position:absolute;top:-3px;bottom:-3px;width:7px;margin-left:-3px;border-radius:3px;background:#1c7ed6;box-shadow:0 0 0 1px #fff;cursor:ew-resize');
  const left = handle(), right = handle();
  const stage = el('div', `position:relative;width:${W}px;touch-action:none;cursor:ew-resize`);
  stage.append(canvas, left, right);
  const axis = el('div', 'display:flex;justify-content:space-between;font:10px ui-monospace,monospace;color:#868e96;margin-top:-4px');
  const facts = el('div', 'font-size:12px;color:#495057;line-height:1.5');

  const range = (label, min, max, onInput) => {
    const input = Object.assign(el('input', 'flex:1;accent-color:#1c7ed6'), { type: 'range', min, max, step: 1 });
    input.oninput = () => onInput(+input.value);
    const row = el('label', `${LABEL};gap:10px`);
    row.append(el('span', 'width:64px', label), input);
    return { row, input };
  };
  const centre = ([a, b]) => (a + b) / 2, width = ([a, b]) => b - a;
  const windowOf = () => display.win[c] ?? [0, 255];
  const setWindow = (mid, wid) => { display.win[c] = [Math.round(mid - wid / 2), Math.round(mid + wid / 2)]; draw(); onChange(); };
  const brightness = range('Brightness', -100, 100, (s) => setWindow(127.5 - s / 100 * 191, width(windowOf())));
  const contrast = range('Contrast', -30, 100, (v) => setWindow(centre(windowOf()), 255 * Math.exp(-v / 100 * WINDOW_SPAN)));
  const foot = el('div', 'display:flex;justify-content:space-between;align-items:center;font-size:12px;color:#495057');
  const showing = el('span');
  const reset = Object.assign(el('button', BTN + ';padding:2px 10px;font-size:12px', 'Reset'), { onclick: () => { delete display.win[c]; draw(); onChange(); } });
  const scale = segmented([['linear', 'Linear'], ['log', 'Log']], 'linear', (k) => { log = k === 'log'; draw(); });
  const extent = typeRange ? segmented([['image', 'Image range'], ['type', `${img.dtype} range`]], 'image', (k) => { byType = k === 'type'; draw(); }) : el('span');
  foot.append(showing, reset);

  const domain = () => {                                           // where the data is, as the histogram widget zooms to it
    const r = stats.find(x => x.c === c), sl = stored(c), lo = sl?.lo ?? r.histogram_min, hi = sl?.hi ?? r.histogram_max;
    let dmin = r.min_intensity, dmax = r.max_intensity;
    if (r.counts && Number.isFinite(r.histogram_min) && r.histogram_max > r.histogram_min) {
      const step = (r.histogram_max - r.histogram_min) / r.counts.length, first = r.counts.findIndex(k => k > 0), last = r.counts.findLastIndex(k => k > 0);
      if (first >= 0) { dmin = r.histogram_min + first * step; dmax = r.histogram_min + (last + 1) * step; }
    }
    dmin = Math.min(...[dmin, lo].filter(Number.isFinite)); dmax = Math.max(...[dmax, hi].filter(Number.isFinite));
    if (byType && typeRange) { dmin = Math.min(dmin, typeRange[0]); dmax = Math.max(dmax, typeRange[1]); }
    return { r, lo, hi, dmin, dmax: dmax > dmin ? dmax : dmin + 1 };
  };
  const valueOf = (g, d) => d.lo + g / 255 * (d.hi - d.lo);
  const xOf = (v, d) => Math.max(0, Math.min(W, (v - d.dmin) / (d.dmax - d.dmin) * W));
  function draw() {
    const d = domain(), [a, b] = windowOf(), g = canvas.getContext('2d'), S = 2;
    g.clearRect(0, 0, W * S, H * S);
    g.fillStyle = '#e9ecef';                                          // values the stored picture cannot tell apart
    g.fillRect(0, 0, xOf(d.lo, d) * S, H * S); g.fillRect(xOf(d.hi, d) * S, 0, W * S, H * S);
    const counts = d.r.counts;
    if (counts) {
      const n = counts.length, step = (d.r.histogram_max - d.r.histogram_min) / n, f = (k) => (log ? Math.log1p(k) : k);
      const peak = f(Math.max(...counts)) || 1, base = rgb[c].map(v => Math.round(v * 0.62));
      g.beginPath(); g.moveTo(xOf(d.dmin, d) * S, H * S);
      for (let i = 0; i < n; i++) {
        const x0 = xOf(d.r.histogram_min + i * step, d) * S, x1 = xOf(d.r.histogram_min + (i + 1) * step, d) * S, y = (H - 2 - f(counts[i]) / peak * (H - 8)) * S;
        g.lineTo(x0, y); g.lineTo(x1, y);
      }
      g.lineTo(xOf(d.dmax, d) * S, H * S); g.closePath();
      g.fillStyle = `rgba(${base.join(',')},.55)`; g.fill();
      g.strokeStyle = rgbCss(base); g.lineWidth = 1.5; g.stroke();
    }
    const xa = xOf(valueOf(a, d), d), xb = xOf(valueOf(b, d), d);
    g.fillStyle = 'rgba(255,255,255,.72)';                           // what the range leaves out
    g.fillRect(0, 0, xa * S, H * S); g.fillRect(xb * S, 0, (W - xb) * S, H * S);
    left.style.left = `${xa}px`; right.style.left = `${xb}px`;
    axis.replaceChildren(el('span', '', fmt(d.dmin)), el('span', '', fmt(d.dmax)));
    showing.textContent = `Showing ${fmt(valueOf(a, d))} – ${fmt(valueOf(b, d))}`;
    reset.style.visibility = display.win[c] ? 'visible' : 'hidden';
    brightness.input.value = Math.round((127.5 - centre([a, b])) / 191 * 100);
    contrast.input.value = Math.round(100 * Math.log(255 / Math.max(1, width([a, b]))) / WINDOW_SPAN);
    facts.replaceChildren(el('div', '', `min ${fmt(d.r.min_intensity)} · max ${fmt(d.r.max_intensity)} · mean ${fmt(d.r.mean_intensity)} · std ${fmt(d.r.std_intensity)}`),
      ...(d.lo > d.dmin || d.hi < d.dmax ? [el('div', FINE, `Grey: values the stored pictures do not keep. They keep the range ${fmt(d.lo)} – ${fmt(d.hi)}.`)] : []));
  }
  let grab = null;
  stage.onpointerdown = (e) => {
    const d = domain(), [a, b] = windowOf(), x = e.clientX - stage.getBoundingClientRect().left;
    grab = Math.abs(x - xOf(valueOf(a, d), d)) <= Math.abs(x - xOf(valueOf(b, d), d)) ? 0 : 1;
    stage.setPointerCapture(e.pointerId); stage.onpointermove(e);
  };
  stage.onpointermove = (e) => {
    if (grab == null) return;
    const d = domain(), x = Math.max(0, Math.min(W, e.clientX - stage.getBoundingClientRect().left));
    const v = d.dmin + x / W * (d.dmax - d.dmin), g = Math.round((v - d.lo) / (d.hi - d.lo) * 255);
    const win = [...windowOf()];
    win[grab] = grab === 0 ? Math.min(g, win[1] - 2) : Math.max(g, win[0] + 2);
    display.win[c] = win;
    draw(); onChange();
  };
  stage.onpointerup = () => { grab = null; };
  if (stats.length > 1 && !pinned) {
    head.append(segmented(stats.map(r => [String(r.c), img.channels[r.c]]), String(c), (key) => { c = +key; draw(); }));
  } else if (img.sizes.C > 1) head.append(el('span', 'font-size:12px;color:#868e96', img.channels[c]));
  const top = el('div', 'display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap'); top.append(extent, scale);
  box.append(head, top, stage, axis, facts, brightness.row, contrast.row, foot);
  draw();
  return box;
}

async function stackNotes(ctx, img) {
  const notes = [];
  for (const axis of img.stack) {
    const L = axis.toLowerCase(), size = img.sizes[axis];
    if (!ctx.schema.dimCols.includes(`dim_${L}`) || size < 8) continue;
    const profile = await planeProfile(ctx, L, 'mean_intensity');
    const block = Math.max(1, Math.ceil(size / Math.max(...[...profile.values()].map(p => p.length))));
    const odd = new Map();                                   // plane -> what each channel did there
    for (const [c, series] of profile) {
      for (const o of oddPlanes(series.map(s => s.v))) {
        const at = series[o.i].i;
        odd.set(at, [...(odd.get(at) ?? []), { c, rel: (o.value - o.typical) / o.typical }]);
      }
    }
    for (const [at, hits] of [...odd].sort((a, b) => a[0] - b[0]).slice(0, 4)) {
      const what = hits.map(h => `${img.sizes.C > 1 ? `${img.channels[h.c]} ` : ''}${h.rel < 0 ? '−' : '+'}${Math.round(100 * Math.abs(h.rel))} %`).join(', ');
      notes.push({ label: `Odd ${axis}`, text: `${axis} ${at + 1}${block > 1 ? `–${at + block}` : ''} differs from the planes around it in mean intensity (${what}). A dropped frame, a flash or a focus jump would look like this.` });
    }
  }
  return notes;
}

async function exposureNotes(ctx, img) {
  const out = [];
  for (const r of await channelStats(ctx)) {
    const who = img.sizes.C > 1 ? `${img.channels[r.c]}: ` : '';
    if (r.bright_clipping_fraction >= SATURATED) out.push({ label: 'Saturated', text: `${who}${(100 * r.bright_clipping_fraction).toFixed(1)} % of the pixels sit at the largest value the data type holds. Differences between them are lost.` });
    if (r.dark_clipping_fraction >= 0.2) out.push({ label: 'Empty', text: `${who}${(100 * r.dark_clipping_fraction).toFixed(0)} % of the pixels are at the lowest possible value. That is a lot of background, or a cut-off.` });
  }
  const [dtypeLo, dtypeHi] = ctx.plot.dtypeRange(img.dtype) ?? [];
  const max = dtypeHi - dtypeLo;
  const widths = img.slices.filter(s => s.kind === 'xy').map(s => (s.hi - s.lo) / max);
  if (max > 0 && widths.length && Math.max(...widths) < 0.25) {
    out.push({ label: 'Low contrast', text: `The pixel values use only about ${Math.round(100 * Math.max(...widths))} % of what ${img.dtype} can hold. Fine for analysis, but dim on screen without stretching.` });
  }
  return out;
}

async function regionNotes(ctx, img) {
  if (!ctx.schema.hasDimSlices || !ctx.schema.allCols.includes('mean_intensity')) return [];
  const where = ctx.sql.dimSubsetWhere({ split: new Set(['x', 'y']) }).join(' AND ');
  const rows = (await ctx.queryRows(`SELECT "dim_x" AS x, "dim_y" AS y, AVG("mean_intensity") AS m FROM pp_all WHERE ${where} GROUP BY 1, 2`))
    .map(r => ({ x: num(r.x), y: num(r.y), m: Number(r.m) })).filter(r => Number.isFinite(r.m));
  if (rows.length < 16) return [];
  const sorted = rows.map(r => r.m).sort((a, b) => a - b);
  const lo = pct(sorted, 0.1), hi = pct(sorted, 0.9), mu = mean(sorted);
  const sd = Math.sqrt(sorted.reduce((a, b) => a + (b - mu) ** 2, 0) / sorted.length);
  const grid = new Map(rows.map(r => [`${r.x},${r.y}`, r.m]));
  const xs = unique(rows.map(r => r.x)), ys = unique(rows.map(r => r.y));
  let diff = 0, n = 0;
  for (const r of rows) {
    const right = grid.get(`${xs[xs.indexOf(r.x) + 1]},${r.y}`), below = grid.get(`${r.x},${ys[ys.indexOf(r.y) + 1]}`);
    for (const v of [right, below]) if (v != null) { diff += Math.abs(v - r.m); n++; }
  }
  const smooth = n && sd > 0 ? (diff / n) / sd : 1;
  if (lo > 0 && hi / lo >= 1.5 && smooth < 0.5) {
    return [{ label: 'Uneven', text: `Brightness changes smoothly across the image: the dimmest tiles average ${lo.toPrecision(3)}, the brightest ${hi.toPrecision(3)}. If the sample itself is uniform, look at illumination or a vignetting effect.` }];
  }
  return [];
}

// ── 0. what the file says about the image ─────────────────────────────────────────────────────

const recorded = (v) => v != null && Number(v) !== 1;          // 1 is what loaders fall back to when the file says nothing

// The numbers of the image as tiles, in the style of the dataset summary: [value, label].
function infoTiles(row, formatBytes) {
  const letters = String(row.dim_order ?? '').split('');
  const spacing = ['X', 'Y', 'Z'].filter(L => recorded(row[`pixel_size_${L}`]));
  return [
    [formatBytes(Number(row.size_bytes)), 'Size on disk'],
    [letters.map(L => row[`size_${L}`]).join(' × '), letters.join(' × ')],
    [row.dtype, 'Data type'],
    ...(spacing.length ? [[spacing.map(L => +Number(row[`pixel_size_${L}`]).toPrecision(4)).join(' × '), `Pixel size ${spacing.join(' × ')}${row.pixel_size_unit ? ` (${row.pixel_size_unit})` : ' (unit not stored)'}`]] : []),
  ].filter(([value]) => value && value !== 'NaN');
}

// What else the file says, as one muted line.
function infoDetails(row) {
  const modified = row.modification_date ? new Date(Number(row.modification_date)).toISOString().slice(0, 16).replace('T', ' ') : null;
  const named = Array.from(row.channel_names ?? []).some(n => n && !UNNAMED.test(n));
  const channels = named ? channelNames(row, Number(row.size_C)).join(', ') : null;
  return [
    row.imported_path && row.imported_path !== '.' ? `Folder ${row.imported_path}` : null,
    modified && `Modified ${modified}`,
    channels && `Channels: ${channels}`,
    row.time_step != null && `Time step ${row.time_step}`,
    row.loader && `Read with ${row.loader}`,
  ].filter(Boolean);
}

// What the file leaves out, so lengths in the report are not mistaken for real units.
function missingMetadata(row) {
  const out = [];
  if (!recorded(row.pixel_size_X) && !recorded(row.pixel_size_Y)) out.push('Pixel size is not recorded in the file; lengths are in pixels.');
  if (Number(row.size_C) > 1 && Array.from(row.channel_names ?? []).every(n => !n || UNNAMED.test(n))) out.push('Channel names are not recorded in the file.');
  return out;
}

const information = {
  id: 'image-info',
  label: 'Image information',
  shortLabel: 'Info',
  group: 'Summary',
  pinned: true,
  scope: 'image',
  info: 'What the file records about the image: size on disk, dimensions, data type, channels and pixel size. ' +
        'Where no pixel size is recorded, lengths in the report are in pixels.',

  requires(schema) { return schema.allCols.includes('slice_views'); },
  requiresData(ctx) { return ctx.singleImage; },
  async render(container, ctx) {
    const row = await imageRow(ctx);
    if (!row) { container.innerHTML = '<div class="no-data">No image data.</div>'; return; }
    const tiles = el('div');
    tiles.className = 'kpi-row';
    tiles.innerHTML = infoTiles(row, ctx.plot.formatBytes).map(([value, label]) =>
      `<div class="kpi-tile"><div class="kpi-value">${ctx.plot.escapeHtml(value)}</div><div class="kpi-label">${ctx.plot.escapeHtml(label)}</div></div>`).join('');
    const details = el('div');
    details.className = 'summary-meta-line';
    details.textContent = infoDetails(row).join(' · ');
    container.append(tiles, details);
    for (const text of missingMetadata(row)) {
      container.append(el('div', `${NOTE};margin-top:8px`, text));
    }
  },
};

export default [information, explorer, tiles, closeups];
