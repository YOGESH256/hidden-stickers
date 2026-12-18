"use strict";
/*
 * Hidden Stickers, running entirely in the browser.
 *
 * The same chain as pipeline/run.py, with our own three models:
 *
 *   1. Find     finder.onnx  boxes the things in the photo        (finder/own.py)
 *   2. Cut out  cutter.onnx  keeps only the thing in each box     (cutout/train_boxed.py)
 *   3. Judge    cutter.onnx's second output + judge.json          (judge/own.py)
 *   4. Finish   white edge, 512 x 512, WebP under 100 KB          (sticker/make.py)
 *
 * The models are run by ONNX Runtime Web (the files in ort/). Nothing is
 * uploaded: the photo is read, cut and saved on this device.
 */

const VERSION = "2"; // change when a model file changes, so browsers fetch the new one

// The same settings as the Python code. Keep the two in step.
const SIZE = 512, MARGIN = 16, OUTLINE = 8, MAX_BYTES = 100000;            // sticker/make.py
const FIND_SIZE = 224, GRID = 56, PASS_MARK = 0.3, MOST = 30;              // finder/own.py
const LONGEST = 2048, MIN_SHARE = 0.008, MIN_SIDE = 96, SAME_BOX = 0.7;    // pipeline/run.py
const ROOM = 0.08, MIN_SUBJECT = 0.05, KEEP_SCORE = 0.5, SAME_STICKER = 0.6;
const CUT_SIZE = 128;                                                       // cutout/boxed.py

const EMOJI = {
  person: "🧑", cat: "🐱", dog: "🐶", bird: "🐦", horse: "🐴", sheep: "🐑", cow: "🐮", elephant: "🐘", bear: "🐻",
  zebra: "🦓", giraffe: "🦒", bicycle: "🚲", car: "🚗", motorcycle: "🏍️", airplane: "✈️", bus: "🚌", train: "🚆",
  truck: "🚚", boat: "⛵", backpack: "🎒", umbrella: "☂️", handbag: "👜", tie: "👔", suitcase: "🧳", "sports ball": "⚽",
  kite: "🪁", skateboard: "🛹", surfboard: "🏄", bottle: "🍾", "wine glass": "🍷", cup: "☕", bowl: "🥣", banana: "🍌",
  apple: "🍎", sandwich: "🥪", orange: "🍊", broccoli: "🥦", carrot: "🥕", "hot dog": "🌭", pizza: "🍕", donut: "🍩",
  cake: "🍰", chair: "🪑", couch: "🛋️", "potted plant": "🪴", bed: "🛏️", tv: "📺", laptop: "💻", "cell phone": "📱",
  book: "📖", clock: "🕒", vase: "🏺", "teddy bear": "🧸", face: "🙂",
};

// ---------- small helpers ----------

function makeCanvas(width, height) {
  const c = document.createElement("canvas");
  c.width = width; c.height = height;
  return { c, ctx: c.getContext("2d", { willReadFrequently: true }) };
}

/* A part of `source` brought to exactly tw x th. Shrinks in steps of at most
   half, so that fine detail is averaged in and not skipped over. */
function resample(source, sx, sy, sw, sh, tw, th) {
  let cur = source, cx = sx, cy = sy, cw = sw, ch = sh;
  for (;;) {
    const nw = Math.max(tw, Math.ceil(cw / 2)), nh = Math.max(th, Math.ceil(ch / 2));
    const next = makeCanvas(nw, nh);
    next.ctx.imageSmoothingEnabled = true;
    next.ctx.imageSmoothingQuality = "high";
    next.ctx.drawImage(cur, cx, cy, cw, ch, 0, 0, nw, nh);
    if (nw === tw && nh === th) return next;
    cur = next.c; cx = 0; cy = 0; cw = nw; ch = nh;
  }
}

/* One number per pixel (0 to 255) as a grey picture, and back. Used for
   see-through strength, which the canvas can then stretch or shrink for us. */
function greyCanvas(values, width, height) {
  const image = new ImageData(width, height);
  for (let i = 0; i < values.length; i++) {
    image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = values[i];
    image.data[4 * i + 3] = 255;
  }
  const out = makeCanvas(width, height);
  out.ctx.putImageData(image, 0, 0);
  return out;
}
function readGrey(canvas) {
  const data = canvas.ctx.getImageData(0, 0, canvas.c.width, canvas.c.height).data;
  const out = new Uint8ClampedArray(data.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = data[4 * i];
  return out;
}
function scaleGrey(values, width, height, newWidth, newHeight) {
  return readGrey(resample(greyCanvas(values, width, height).c, 0, 0, width, height, newWidth, newHeight));
}

/* Canvas pixels -> the numbers a model reads: red, green and blue planes,
   each brought to about -2..2, plus an optional 4th plane. */
function modelInput(canvas, fourth) {
  const { width, height } = canvas.c, n = width * height;
  const data = canvas.ctx.getImageData(0, 0, width, height).data;
  const out = new Float32Array((fourth ? 4 : 3) * n);
  for (let i = 0; i < n; i++) {
    out[i] = data[4 * i] / 63.75 - 2;
    out[n + i] = data[4 * i + 1] / 63.75 - 2;
    out[2 * n + i] = data[4 * i + 2] / 63.75 - 2;
  }
  if (fourth) out.set(fourth, 3 * n);
  return new ort.Tensor("float32", out, [1, fourth ? 4 : 3, height, width]);
}

const squash = v => 1 / (1 + Math.exp(-v));
const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
function overlap(a, b) {
  const shared = area([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]);
  const together = area(a) + area(b) - shared;
  return together ? shared / together : 0;
}
const paint = () => new Promise(done => requestAnimationFrame(() => setTimeout(done, 0)));

// ---------- loading the models ----------

let models = null;

async function fetchBytes(url, onBytes) {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error("could not load " + url + " (" + reply.status + ")");
  const reader = reply.body.getReader(), parts = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); total += value.length; onBytes(value.length);
  }
  const out = new Uint8Array(total);
  let at = 0;
  for (const part of parts) { out.set(part, at); at += part.length; }
  return out;
}

function loadModels(say) {
  if (!models) {
    models = (async () => {
      ort.env.wasm.wasmPaths = new URL("ort/", location.href).href; // must be a full address
      // Several processor cores, where the browser allows it (see _headers).
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      let got = 0;
      const count = n => { got += n; say("Loading the models… " + (got / 1e6).toFixed(0) + " MB"); };
      const [finderBytes, cutterBytes, judge, kinds] = await Promise.all([
        fetchBytes("models/finder.onnx?v=" + VERSION, count),
        fetchBytes("models/cutter.onnx?v=" + VERSION, count),
        fetch("models/judge.json?v=" + VERSION).then(r => r.json()),
        fetch("models/kinds.json?v=" + VERSION).then(r => r.json()),
      ]);
      say("Starting the models…");
      await paint();
      const options = { executionProviders: ["wasm"] };
      const finder = await ort.InferenceSession.create(finderBytes, options);
      const cutter = await ort.InferenceSession.create(cutterBytes, options);
      return { finder, cutter, judge, kinds };
    })();
    models.catch(() => { models = null; }); // a failed load can be tried again
  }
  return models;
}

// ---------- step 1: find ----------

async function find(photo, m) {
  const small = resample(photo.c, 0, 0, photo.c.width, photo.c.height, FIND_SIZE, FIND_SIZE);
  const out = (await m.finder.run({ picture: modelInput(small) })).answer.data;
  const cells = GRID * GRID, kinds = m.kinds.length, W = photo.c.width, H = photo.c.height, found = [];
  // The finder paints "is a thing centred here?" pictures. The first is for
  // the 80 everyday kinds. A newer finder paints one more, for faces. (It
  // paints a third, "other things", which it did not learn well: not used.)
  const pictures = [{ at: 0, label: null }];
  if (out.length >= (3 + kinds + 2) * cells) pictures.push({ at: (3 + kinds) * cells, label: "face" });
  for (const picture of pictures) for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) {
    const i = y * GRID + x, here = out[picture.at + i];
    if (squash(here) <= PASS_MARK) continue;
    // Counts only if no neighbouring cell is surer: one answer per thing.
    let peak = true;
    for (let dy = -1; dy <= 1 && peak; dy++) for (let dx = -1; dx <= 1; dx++) {
      const ny = y + dy, nx = x + dx;
      if (ny >= 0 && ny < GRID && nx >= 0 && nx < GRID && out[picture.at + ny * GRID + nx] > here) { peak = false; break; }
    }
    if (!peak) continue;
    let kind = 0;
    for (let k = 1; k < kinds; k++) if (out[(3 + k) * cells + i] > out[(3 + kind) * cells + i]) kind = k;
    const cx = (x + 0.5) / GRID, cy = (y + 0.5) / GRID, w = squash(out[cells + i]), h = squash(out[2 * cells + i]);
    found.push({
      sure: squash(here), label: picture.label || m.kinds[kind],
      box: [Math.round(Math.max(0, cx - w / 2) * W), Math.round(Math.max(0, cy - h / 2) * H),
            Math.round(Math.min(1, cx + w / 2) * W), Math.round(Math.min(1, cy + h / 2) * H)],
    });
  }
  return found.sort((a, b) => b.sure - a.sure).slice(0, MOST);
}

/* Drop boxes too small to make a sticker and boxes that repeat another.
   Of two nearly equal boxes the smaller wins. Biggest first in the result. */
function filterRegions(regions, W, H) {
  const kept = [];
  for (const region of [...regions].sort((a, b) => area(a.box) - area(b.box))) {
    const [l, t, r, b] = region.box;
    if (Math.min(r - l, b - t) < MIN_SIDE || area(region.box) < MIN_SHARE * W * H) continue;
    if (kept.some(other => overlap(region.box, other.box) >= SAME_BOX)) continue;
    kept.push(region);
  }
  return kept.sort((a, b) => area(b.box) - area(a.box));
}

function withRoom(box, W, H) {
  const dx = Math.round((box[2] - box[0]) * ROOM), dy = Math.round((box[3] - box[1]) * ROOM);
  return [Math.max(0, box[0] - dx), Math.max(0, box[1] - dy), Math.min(W, box[2] + dx), Math.min(H, box[3] + dy)];
}

// ---------- step 2: cut out ----------

/* For every pixel of `frame` (the box with some room): how much it belongs
   to the thing the box was drawn for, 0 to 255. */
async function cutOut(photo, box, frame, m) {
  const fw = frame[2] - frame[0], fh = frame[3] - frame[1];
  const picture = resample(photo.c, frame[0], frame[1], fw, fh, CUT_SIZE, CUT_SIZE);
  // The 4th plane tells the model where the box is: 2 inside it, -2 outside.
  const layer = new Float32Array(CUT_SIZE * CUT_SIZE).fill(-2);
  const x0 = Math.max(0, Math.round((box[0] - frame[0]) / fw * CUT_SIZE)), x1 = Math.min(CUT_SIZE - 1, Math.round((box[2] - frame[0]) / fw * CUT_SIZE - 1));
  const y0 = Math.max(0, Math.round((box[1] - frame[1]) / fh * CUT_SIZE)), y1 = Math.min(CUT_SIZE - 1, Math.round((box[3] - frame[1]) / fh * CUT_SIZE - 1));
  for (let y = y0; y <= y1; y++) layer.fill(2, y * CUT_SIZE + x0, y * CUT_SIZE + x1 + 1);
  const out = (await m.cutter.run({ picture: modelInput(picture, layer) }, ["answer"])).answer.data;
  const small = new Uint8ClampedArray(out.length);
  for (let i = 0; i < out.length; i++) small[i] = squash(out[i]) * 255;
  return scaleGrey(small, CUT_SIZE, CUT_SIZE, fw, fh);
}

// ---------- step 4 (used by step 3 too): tidy and finish ----------

/* Number every connected area of a yes/no picture. */
function blobs(mask, width, height) {
  const labels = new Int32Array(width * height), sizes = [], stack = [];
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue;
    const number = sizes.length + 1;
    let size = 0;
    labels[start] = number; stack.push(start);
    while (stack.length) {
      const i = stack.pop(), x = i % width, y = (i - x) / width;
      size++;
      if (y > 0 && mask[i - width] && !labels[i - width]) { labels[i - width] = number; stack.push(i - width); }
      if (y < height - 1 && mask[i + width] && !labels[i + width]) { labels[i + width] = number; stack.push(i + width); }
      if (x > 0 && mask[i - 1] && !labels[i - 1]) { labels[i - 1] = number; stack.push(i - 1); }
      if (x < width - 1 && mask[i + 1] && !labels[i + 1]) { labels[i + 1] = number; stack.push(i + 1); }
    }
    sizes.push(size);
  }
  return { labels, sizes };
}

/* Grow (take the biggest) or shrink (take the smallest) a yes/no picture
   over each pixel's 5 x 5 neighbourhood. */
function spread5(mask, width, height, grow) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let value = grow ? 0 : 1;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const v = mask[Math.min(height - 1, Math.max(0, y + dy)) * width + Math.min(width - 1, Math.max(0, x + dx))];
      value = grow ? (v > value ? v : value) : (v < value ? v : value);
    }
    out[y * width + x] = value;
  }
  return out;
}

/* Drop stray patches, close small holes and make the soft edge crisper.
   Returns the new strength per pixel, or null when nothing is left. */
function tidy(alpha, width, height) {
  // Find the main shape on a small copy (fast), then apply it at full size.
  const scale = Math.min(1, 128 / width, 128 / height);
  const sw = Math.max(1, Math.round(width * scale)), sh = Math.max(1, Math.round(height * scale));
  const small = scaleGrey(alpha, width, height, sw, sh);
  const mask = new Uint8Array(small.length);
  for (let i = 0; i < small.length; i++) mask[i] = small[i] >= 128 ? 1 : 0;
  const { labels, sizes } = blobs(mask, sw, sh);
  if (!sizes.length) return null;
  const biggest = 1 + sizes.indexOf(Math.max(...sizes));
  const keep = new Uint8Array(mask.length);
  let kept = 0;
  for (let i = 0; i < keep.length; i++) if (labels[i] === biggest) { keep[i] = 1; kept++; }
  // Small holes: empty areas inside the shape that do not reach the edge.
  const empty = new Uint8Array(keep.length);
  for (let i = 0; i < keep.length; i++) empty[i] = 1 - keep[i];
  const holes = blobs(empty, sw, sh), atEdge = new Set();
  for (let x = 0; x < sw; x++) { atEdge.add(holes.labels[x]); atEdge.add(holes.labels[(sh - 1) * sw + x]); }
  for (let y = 0; y < sh; y++) { atEdge.add(holes.labels[y * sw]); atEdge.add(holes.labels[y * sw + sw - 1]); }
  const solid = keep.slice();
  for (let i = 0; i < solid.length; i++) {
    const hole = holes.labels[i];
    if (hole && !atEdge.has(hole) && holes.sizes[hole - 1] <= 0.03 * kept) solid[i] = 1;
  }
  const times255 = values => Uint8ClampedArray.from(values, v => v * 255);
  const keepBig = scaleGrey(times255(spread5(keep, sw, sh, true)), sw, sh, width, height);
  const insideBig = scaleGrey(times255(spread5(solid, sw, sh, false)), sw, sh, width, height);
  const out = new Uint8ClampedArray(alpha.length);
  for (let i = 0; i < out.length; i++) {
    const strength = Math.max(alpha[i] / 255 * keepBig[i] / 255, insideBig[i] / 255);
    out[i] = Math.min(1, Math.max(0, (strength - 0.5) * 3 + 0.5)) * 255; // steepen the fade at the edge
  }
  return out;
}

/* A blur close to a Gaussian one, made of three passes of plain averaging. */
function blur(values, width, height, sigma) {
  const ideal = Math.sqrt(12 * sigma * sigma / 3 + 1);
  let low = Math.floor(ideal);
  if (low % 2 === 0) low--;
  const lows = Math.round((12 * sigma * sigma - 3 * low * low - 12 * low - 9) / (-4 * low - 4));
  let cur = values;
  for (let pass = 0; pass < 3; pass++) {
    const r = ((pass < lows ? low : low + 2) - 1) / 2;
    if (r <= 0) continue;
    const across = new Float32Array(cur.length), down = new Float32Array(cur.length), d = 2 * r + 1;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      let sum = 0;
      for (let k = -r; k <= r; k++) sum += cur[row + Math.min(width - 1, Math.max(0, k))];
      for (let x = 0; x < width; x++) {
        across[row + x] = sum / d;
        sum += cur[row + Math.min(width - 1, x + r + 1)] - cur[row + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -r; k <= r; k++) sum += across[Math.min(height - 1, Math.max(0, k)) * width + x];
      for (let y = 0; y < height; y++) {
        down[y * width + x] = sum / d;
        sum += across[Math.min(height - 1, y + r + 1) * width + x] - across[Math.max(0, y - r) * width + x];
      }
    }
    cur = down;
  }
  return cur;
}

/* A tidied cut-out -> 512 x 512 sticker with a white edge and a margin. */
function finish(photo, frame, alpha) {
  const fw = frame[2] - frame[0], fh = frame[3] - frame[1];
  let left = fw, top = fh, right = -1, bottom = -1;
  for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) if (alpha[y * fw + x] > 31) {
    if (x < left) left = x; if (x > right) right = x; if (y < top) top = y; if (y > bottom) bottom = y;
  }
  if (right < 0) return null;
  const bw = right - left + 1, bh = bottom - top + 1;
  const subject = makeCanvas(bw, bh);
  const pixels = photo.ctx.getImageData(frame[0] + left, frame[1] + top, bw, bh);
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) pixels.data[4 * (y * bw + x) + 3] = alpha[(top + y) * fw + left + x];
  subject.ctx.putImageData(pixels, 0, 0);
  // Largest size that still leaves room for the edge and the margin.
  const room = SIZE - 2 * (MARGIN + OUTLINE), scale = Math.min(room / bw, room / bh);
  const nw = Math.max(1, Math.round(bw * scale)), nh = Math.max(1, Math.round(bh * scale));
  const placed = makeCanvas(SIZE, SIZE);
  placed.ctx.drawImage(resample(subject.c, 0, 0, bw, bh, nw, nh).c, Math.floor((SIZE - nw) / 2), MARGIN + OUTLINE + Math.floor((room - nh) / 2));
  const image = placed.ctx.getImageData(0, 0, SIZE, SIZE), data = image.data;
  // White edge: take the subject's shape, swell it by about 8 pixels (blur a
  // hard shape and keep everything above a low level), then soften its rim.
  let shape = new Float32Array(SIZE * SIZE);
  for (let i = 0; i < shape.length; i++) shape[i] = data[4 * i + 3] > 127 ? 1 : 0;
  shape = blur(shape, SIZE, SIZE, OUTLINE * 0.75);
  for (let i = 0; i < shape.length; i++) shape[i] = shape[i] > 23 / 255 ? 1 : 0;
  const edge = blur(shape, SIZE, SIZE, 1);
  for (let i = 0; i < edge.length; i++) {
    const a = data[4 * i + 3] / 255, white = edge[i] * (1 - a), total = a + white;
    if (total <= 0) continue;
    for (let c = 0; c < 3; c++) data[4 * i + c] = (data[4 * i + c] * a + 255 * white) / total;
    data[4 * i + 3] = total * 255;
  }
  placed.ctx.putImageData(image, 0, 0);
  return placed;
}

/* Which part of the photo a cut-out shows: a small yes/no picture of the whole photo. */
function ground(alpha, frame, W, H) {
  const fw = frame[2] - frame[0], fh = frame[3] - frame[1], side = 128;
  const whole = makeCanvas(side, side);
  whole.ctx.fillStyle = "#000"; whole.ctx.fillRect(0, 0, side, side);
  whole.ctx.drawImage(greyCanvas(alpha, fw, fh).c, frame[0] / W * side, frame[1] / H * side, fw / W * side, fh / H * side);
  return readGrey(whole).map(v => (v >= 128 ? 1 : 0));
}

// ---------- step 3: judge ----------

async function judge(sticker, m) {
  const side = m.judge.size, picture = makeCanvas(side, side);
  picture.ctx.fillStyle = "rgb(128,128,128)"; // stickers are see-through; the model needs a solid picture
  picture.ctx.fillRect(0, 0, side, side);
  picture.ctx.imageSmoothingQuality = "high";
  picture.ctx.drawImage(sticker.c, 0, 0, side, side);
  const everywhere = new Float32Array(side * side).fill(2); // "the whole picture is the thing to look at"
  const features = (await m.cutter.run({ picture: modelInput(picture, everywhere) }, ["features"])).features.data;
  let total = m.judge.offset;
  for (let i = 0; i < features.length; i++) total += (features[i] - m.judge.mean[i]) / m.judge.spread[i] * m.judge.weights[i];
  return squash(total);
}

// ---------- saving ----------

const toBlob = (canvas, type, quality) => new Promise(done => canvas.toBlob(done, type, quality));

/* WebP within WhatsApp's 100 KB, at the best quality that fits. Browsers
   that cannot write WebP (Safari) hand back a PNG instead; that is kept. */
async function encode(sticker) {
  let best = null;
  for (const quality of [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]) {
    const blob = await toBlob(sticker.c, "image/webp", quality);
    if (!blob || blob.type !== "image/webp") return toBlob(sticker.c, "image/png");
    best = blob;
    if (blob.size <= MAX_BYTES) break;
  }
  return best;
}

let crcTable = null;
function crc32(bytes) {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c >>> 0;
    }
  }
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

/* A plain .zip of the given files (stored, not squeezed: WebP is already small). */
function zip(files) {
  const parts = [], central = [];
  let offset = 0;
  for (const file of files) {
    const name = new TextEncoder().encode(file.name), crc = crc32(file.bytes), size = file.bytes.length;
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);
    local.setUint16(12, 33, true); local.setUint32(14, crc, true); local.setUint32(18, size, true); local.setUint32(22, size, true);
    local.setUint16(26, name.length, true);
    parts.push(new Uint8Array(local.buffer), name, file.bytes);
    const entry = new DataView(new ArrayBuffer(46));
    entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true); entry.setUint16(8, 0x0800, true);
    entry.setUint16(14, 33, true); entry.setUint32(16, crc, true); entry.setUint32(20, size, true); entry.setUint32(24, size, true);
    entry.setUint16(28, name.length, true); entry.setUint32(42, offset, true);
    central.push(new Uint8Array(entry.buffer), name);
    offset += 30 + name.length + size;
  }
  const centralSize = central.reduce((sum, part) => sum + part.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, centralSize, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, new Uint8Array(end.buffer)], { type: "application/zip" });
}

// ---------- the whole chain ----------

async function loadPhoto(file) {
  const url = URL.createObjectURL(file), image = new Image();
  try {
    image.src = url;
    await image.decode();
  } catch (problem) {
    throw new Error("That file could not be opened as a photo. Use JPG, PNG or WebP.");
  } finally {
    URL.revokeObjectURL(url);
  }
  // Very large photos are shrunk: a sticker is only 512 pixels wide.
  const scale = Math.min(1, LONGEST / Math.max(image.naturalWidth, image.naturalHeight));
  const width = Math.max(1, Math.round(image.naturalWidth * scale)), height = Math.max(1, Math.round(image.naturalHeight * scale));
  return resample(image, 0, 0, image.naturalWidth, image.naturalHeight, width, height);
}

async function makeStickers(file, options, say) {
  const started = performance.now(), times = {};
  const clock = async (name, work) => { const t = performance.now(); const out = await work(); times[name] = (times[name] || 0) + performance.now() - t; return out; };
  const photo = await loadPhoto(file);
  const m = await clock("load", () => loadModels(say));
  const W = photo.c.width, H = photo.c.height;

  say("Finding things…"); await paint();
  const found = await clock("find", () => find(photo, m));
  const regions = filterRegions(found, W, H);

  const candidates = [];
  for (let n = 0; n < regions.length; n++) {
    say("Cutting out " + (n + 1) + " of " + regions.length + "…"); await paint();
    const region = regions[n], frame = withRoom(region.box, W, H);
    const alpha = await clock("cut", () => cutOut(photo, region.box, frame, m));
    let sum = 0;
    for (let i = 0; i < alpha.length; i++) sum += alpha[i];
    if (sum / alpha.length / 255 < MIN_SUBJECT) continue; // almost nothing left after cutting out
    const tidied = await clock("finish", async () => tidy(alpha, frame[2] - frame[0], frame[3] - frame[1]));
    const sticker = tidied && await clock("finish", async () => finish(photo, frame, tidied));
    if (!sticker) continue;
    candidates.push({ label: region.label, box: region.box, sticker, ground: ground(tidied, frame, W, H) });
  }

  for (let n = 0; n < candidates.length; n++) {
    say("Judging " + (n + 1) + " of " + candidates.length + "…"); await paint();
    candidates[n].score = await clock("judge", () => judge(candidates[n].sticker, m));
  }
  candidates.sort((a, b) => b.score - a.score);
  // Of stickers showing nearly the same part of the photo, the better one stays.
  const unique = [];
  for (const candidate of candidates) {
    const repeat = unique.some(other => {
      let shared = 0, together = 0;
      for (let i = 0; i < candidate.ground.length; i++) { shared += candidate.ground[i] & other.ground[i]; together += candidate.ground[i] | other.ground[i]; }
      return together && shared / together >= SAME_STICKER;
    });
    if (!repeat) unique.push(candidate);
  }
  const stickers = [];
  for (const candidate of unique) {
    const kept = candidate.score >= KEEP_SCORE;
    if (!kept && !options.all) continue;
    const blob = await clock("save", () => encode(candidate.sticker));
    const kind = blob.type === "image/webp" ? "webp" : "png";
    const name = "sticker_" + (stickers.length + 1) + "_" + candidate.label.replace(/[^a-z0-9]+/g, "_") + "." + kind;
    stickers.push({ label: candidate.label, box: candidate.box, score: candidate.score, kept, blob, name, emoji: EMOJI[candidate.label] || "" });
  }
  return { photo, width: W, height: H, found: found.length, stickers, times, seconds: (performance.now() - started) / 1000 };
}

// ---------- the page ----------

const $ = id => document.getElementById(id);
let busy = false, last = null, urls = [];

function say(text, error) { $("summary").textContent = text; $("summary").className = error ? "error" : ""; }

function render(result) {
  const grid = $("grid"), boxes = $("boxes");
  grid.replaceChildren(); boxes.replaceChildren();
  urls.forEach(url => URL.revokeObjectURL(url)); urls = [];
  const kept = result.stickers.filter(s => s.kept);
  const png = result.stickers.some(s => s.blob.type !== "image/webp");
  say(result.stickers.length
    ? result.found + " things found, " + kept.length + (kept.length === 1 ? " sticker" : " stickers") + " kept · " + result.seconds.toFixed(0) + " s"
    : "No stickers found in this photo. Try one with clearer, larger things in it.");
  $("note").textContent = png ? "This browser cannot save WebP, so the stickers are PNG files." : "";
  $("empty").hidden = result.stickers.length > 0;
  $("zip").hidden = kept.length === 0;
  if (kept.length) {
    Promise.all(kept.map(async s => ({ name: s.name, bytes: new Uint8Array(await s.blob.arrayBuffer()) }))).then(files => {
      const url = URL.createObjectURL(zip(files));
      urls.push(url); $("zip").href = url; $("zip").download = "stickers.zip";
    });
  }
  result.stickers.forEach((s, n) => {
    const box = document.createElement("div");
    box.className = "box" + (s.kept ? "" : " dropped");
    box.style.cssText = "left:" + s.box[0] / result.width * 100 + "%;top:" + s.box[1] / result.height * 100 + "%;width:" +
      (s.box[2] - s.box[0]) / result.width * 100 + "%;height:" + (s.box[3] - s.box[1]) / result.height * 100 + "%";
    const tag = document.createElement("i"); tag.textContent = n + 1; box.append(tag); boxes.append(box);

    const url = URL.createObjectURL(s.blob); urls.push(url);
    const card = document.createElement("div");
    card.className = "sticker in" + (s.kept ? "" : " dropped");
    card.style.setProperty("--tilt", ((n * 37) % 9 - 4) + "deg"); card.style.setProperty("--n", n);
    const art = document.createElement("a"); art.className = "art"; art.download = s.name; art.href = url; art.title = "Tap to save";
    const num = document.createElement("span"); num.className = "num"; num.textContent = n + 1;
    const img = document.createElement("img"); img.src = url; img.alt = s.label + " sticker";
    art.append(num, img);
    const name = document.createElement("div"); name.className = "name"; name.textContent = (s.emoji + " " + s.label).trim();
    const meta = document.createElement("div"); meta.className = "meta";
    const meter = document.createElement("span"); meter.className = "meter"; meter.title = "Judge score " + s.score.toFixed(2);
    const fill = document.createElement("b"); fill.style.width = Math.round(s.score * 100) + "%"; meter.append(fill);
    const score = document.createElement("span"); score.textContent = (s.kept ? "judge " : "rejected ") + s.score.toFixed(2);
    const size = document.createElement("span"); size.textContent = Math.round(s.blob.size / 1000) + " KB";
    meta.append(meter, score, size);
    card.append(art, name, meta); grid.append(card);
    const light = on => { card.classList.toggle("lit", on); box.classList.toggle("lit", on); };
    for (const el of [card, box]) { el.onmouseenter = () => light(true); el.onmouseleave = () => light(false); }
  });
}

async function make(file, options) {
  if (busy || !file) return null;
  busy = true; last = file;
  $("grid").replaceChildren(); $("boxes").replaceChildren(); $("zip").hidden = true; $("empty").hidden = true; $("note").textContent = "";
  $("frame").classList.add("busy");
  try {
    const result = await makeStickers(file, options || { all: $("all").checked }, text => say(text));
    $("photo").src = result.photo.c.toDataURL("image/jpeg", 0.85); $("photo").hidden = false; $("invite").hidden = true;
    render(result);
    return result;
  } catch (problem) {
    say(problem.message || String(problem), true); $("empty").hidden = false;
    throw problem;
  } finally {
    $("frame").classList.remove("busy"); busy = false;
  }
}

function start() {
  const drop = $("drop"), file = $("file");
  const go = f => {
    if (!f) return;
    // Show the photo straight away; the models may take a moment the first time.
    const url = URL.createObjectURL(f);
    $("photo").onload = () => URL.revokeObjectURL(url);
    $("photo").src = url; $("photo").hidden = false; $("invite").hidden = true;
    make(f).catch(() => {});
  };
  drop.onclick = () => file.click();
  file.onchange = () => { go(file.files[0]); file.value = ""; };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); go(e.dataTransfer.files[0]); };
  document.onpaste = e => go([...e.clipboardData.files][0]);
  $("all").onchange = () => { if (last) make(last).catch(() => {}); };
}

window.HiddenStickers = { make };
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
