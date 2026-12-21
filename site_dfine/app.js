"use strict";
/*
 * Hidden Stickers, running entirely in the browser. A TEST COPY: not the live app (that is site/).
 *
 * What differs from site/app.js, and nothing else:
 *
 *   - Finding is done by D-FINE nano, a ready-made finder (ustc-community/dfine-nano-coco,
 *     exported by scripts/diagnostics/export_dfine.py), with ONE look at the photo at 640 pixels,
 *     instead of our own finder's five looks at 224.
 *   - D-FINE nano knows no faces. Where they come from is chosen in the address:
 *     ?faces=yunet  YuNet, a small ready-made face finder (the default)
 *     ?faces=ours   our own finder, one look, used for its face boxes only
 *     ?faces=none   no faces, so no head stickers
 *   - A box may fall a little short of the size limits and still be kept (BOX_SLACK).
 *   - Three settings that can be tried from the address (scripts/diagnostics/app_chain.py measures them):
 *     ?mark=0.4     D-FINE nano's pass mark
 *     ?rank=judge   of two stickers showing the same thing, keep the one the judge scores higher (as the live app does);
 *                   ?rank=both keeps the one with the higher judge score x finder's sureness
 *     ?inside=1     drop a box that lies mostly inside a surer box of the same kind; ?inside=0 keeps it
 *
 * The chain, with our own cutter and judge:
 *
 *   1. Find     dfine_n_640_32.onnx  boxes the things in the photo
 *   2. Cut out  cutter.onnx  keeps only the thing in each box     (cutout/train_boxed.py)
 *   3. Judge    judge.onnx   scores every sticker, best first     (judge/distil.py)
 *   4. Finish   white edge, 512 x 512, WebP under 100 KB          (sticker/make.py)
 *
 * Finding is generous: many boxes, a lot of them junk. The judge sorts them,
 * the best few are shown as the gold row, and the rest wait under "show more".
 *
 * The models are run by ONNX Runtime Web (the files in ort/). Nothing is
 * uploaded: the photo is read, cut and saved on this device.
 */

const VERSION = "dfine-1"; // change when a model file changes, so browsers fetch the new one
const ASKED = new URLSearchParams(location.search);
const FACES = ASKED.get("faces") || "yunet"; // where face boxes come from: yunet, ours or none
const RANK = ASKED.get("rank") || "both";    // repeats: "both" keeps the higher judge score x sureness, "judge" the higher judge score
const DROP_INSIDE = (ASKED.get("inside") || "1") === "1", INSIDE = 0.7; // "mostly inside": this share of the box's area lies in the surer box

// The same settings as the Python code. Keep the two in step.
const SIZE = 512, MARGIN = 16, OUTLINE = 8, MAX_BYTES = 100000;            // sticker/make.py
const FIND_SIZE = 224, GRID = 56, MOST = 30;                               // finder/own.py (now only for face boxes)
const DFINE_SIZE = 640, DFINE_GUESSES = 300;                               // D-FINE nano: its picture size, its guesses a photo
const DFINE_MARK = +(ASKED.get("mark") || 0.4);                            // ... and its pass mark
const FACE_MARK = 0.2;                                                     // our own finder's face boxes: as sure as this or more (finder/own.py, GENEROUS_MARK)
const YUNET_SIZE = 640, YUNET_MARK = 0.7, YUNET_SAME = 0.3;                // YuNet: picture size, pass mark, and how much two boxes on one face overlap
// Generous finding: speak up when less sure, and look at the whole photo and at four zoomed-in pieces of it.
const GENEROUS_MARK = 0.2, EDGE = 0.02, SAME = 0.5;
const WHOLE = [0, 0, 1, 1], PIECES = [[0, 0, 0.6, 0.6], [0.4, 0, 1, 0.6], [0, 0.4, 0.6, 1], [0.4, 0.4, 1, 1]];
const LONGEST = 2048, MIN_SHARE = 0.008, MIN_SIDE = 96, SAME_BOX = 0.7;    // pipeline/run.py
// The size limits are meant for the thing. A finder's box often comes out a little smaller than the thing,
// so a box may fall this far short of them and still be kept (pipeline/run.py, BOX_SLACK).
const BOX_SLACK = 0.85;
const ROOM = 0.08, MIN_SUBJECT = 0.05, KEEP_SCORE = 0.5, SAME_STICKER = 0.6;
const CUT_SIZE = 128;                                                       // cutout/boxed.py
const JUDGE_SIZE = 256;                                                     // judge/distil.py
// Head stickers (pipeline/run.py): a face is not cut out afresh, which our cut-out model is poor at.
// The cut-out of the person it belongs to is trimmed to the head; the face box only says where that is.
const HEAD_GROW = [0.45, 0.55, 0.45, 0.45], HEAD_COVER = 0.6, HEAD_MIN_SIDE = 48;
// The gold row: the best GOLD_MOST stickers scoring KEEP_SCORE or more, and any others the judge is surer of than GOLD_SURE.
const GOLD_MOST = 3, GOLD_SURE = 0.7;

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
      const faceFile = FACES === "ours" ? "models/finder.onnx" : FACES === "yunet" ? "models/yunet.onnx" : null;
      const [dfineBytes, cutterBytes, judgeBytes, kinds, faceBytes] = await Promise.all([
        fetchBytes("models/dfine_n_640_32.onnx?v=" + VERSION, count),
        fetchBytes("models/cutter.onnx?v=" + VERSION, count),
        fetchBytes("models/judge.onnx?v=" + VERSION, count),
        fetch("models/kinds.json?v=" + VERSION).then(r => r.json()), // D-FINE nano's 80 kinds are COCO's, in the same order as ours
        faceFile ? fetchBytes(faceFile + "?v=" + VERSION, count) : null,
      ]);
      say("Starting the models…");
      await paint();
      const options = { executionProviders: ["wasm"] };
      const dfine = await ort.InferenceSession.create(dfineBytes, options);
      const cutter = await ort.InferenceSession.create(cutterBytes, options);
      const judge = await ort.InferenceSession.create(judgeBytes, options);
      const finder = FACES === "ours" ? await ort.InferenceSession.create(faceBytes, options) : null;
      const yunet = FACES === "yunet" ? await ort.InferenceSession.create(faceBytes, options) : null;
      return { dfine, finder, yunet, cutter, judge, kinds };
    })();
    models.catch(() => { models = null; }); // a failed load can be tried again
  }
  return models;
}

// ---------- step 1: find ----------

/* One look at one part of the photo. `view` is that part as shares of the
   photo: [left, top, right, bottom]. Gives boxes as shares of the view. */
async function look(photo, view, m) {
  const W = photo.c.width, H = photo.c.height;
  const left = Math.round(view[0] * W), top = Math.round(view[1] * H);
  const small = resample(photo.c, left, top, Math.round(view[2] * W) - left, Math.round(view[3] * H) - top, FIND_SIZE, FIND_SIZE);
  const out = (await m.finder.run({ picture: modelInput(small) })).answer.data;
  const cells = GRID * GRID, kinds = m.kinds.length, found = [];
  // The finder paints "is a thing centred here?" pictures. The first is for
  // the 80 everyday kinds. A newer finder paints two more: faces, and other things.
  const pictures = [{ at: 0, label: null, sort: "coco" }];
  if (out.length >= (3 + kinds + 2) * cells) {
    pictures.push({ at: (3 + kinds) * cells, label: "face", sort: "face" }, { at: (3 + kinds + 1) * cells, label: "thing", sort: "thing" });
  }
  for (const picture of pictures) for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) {
    const i = y * GRID + x, here = out[picture.at + i];
    if (squash(here) <= GENEROUS_MARK) continue;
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
      sure: squash(here), label: picture.label || m.kinds[kind], sort: picture.sort,
      box: [Math.max(0, cx - w / 2), Math.max(0, cy - h / 2), Math.min(1, cx + w / 2), Math.min(1, cy + h / 2)],
    });
  }
  return found.sort((a, b) => b.sure - a.sure).slice(0, MOST);
}

/* D-FINE nano's one look at the whole photo, squeezed to 640 x 640. It hands back 300 guesses:
   for each, a score per kind and a box (centre, width, height as shares of the photo). */
async function lookDfine(photo, m) {
  const W = photo.c.width, H = photo.c.height, n = DFINE_SIZE * DFINE_SIZE;
  const small = resample(photo.c, 0, 0, W, H, DFINE_SIZE, DFINE_SIZE);
  const data = small.ctx.getImageData(0, 0, DFINE_SIZE, DFINE_SIZE).data, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = data[4 * i] / 255; x[n + i] = data[4 * i + 1] / 255; x[2 * n + i] = data[4 * i + 2] / 255; } // this finder wants plain 0..1
  const out = await m.dfine.run({ picture: new ort.Tensor("float32", x, [1, 3, DFINE_SIZE, DFINE_SIZE]) });
  const scores = out.scores.data, boxes = out.boxes.data, kinds = m.kinds.length, found = [];
  for (let q = 0; q < DFINE_GUESSES; q++) {
    let kind = 0;
    for (let k = 1; k < kinds; k++) if (scores[q * kinds + k] > scores[q * kinds + kind]) kind = k;
    const sure = squash(scores[q * kinds + kind]);
    if (sure <= DFINE_MARK) continue;
    const cx = boxes[4 * q], cy = boxes[4 * q + 1], w = boxes[4 * q + 2], h = boxes[4 * q + 3];
    found.push({ sure, label: m.kinds[kind], box: [Math.max(0, cx - w / 2), Math.max(0, cy - h / 2), Math.min(1, cx + w / 2), Math.min(1, cy + h / 2)] });
  }
  return found;
}

/* YuNet's faces. The photo is fitted into 640 x 640 without stretching; it wants blue, green, red at 0..255.
   For each cell of three grids it gives "a face is centred near here" and that face's box. */
async function lookYunet(photo, m) {
  const W = photo.c.width, H = photo.c.height, k = YUNET_SIZE / Math.max(W, H), w = Math.round(W * k), h = Math.round(H * k), n = YUNET_SIZE * YUNET_SIZE;
  const fitted = makeCanvas(YUNET_SIZE, YUNET_SIZE);
  fitted.ctx.drawImage(resample(photo.c, 0, 0, W, H, w, h).c, 0, 0);
  const data = fitted.ctx.getImageData(0, 0, YUNET_SIZE, YUNET_SIZE).data, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = data[4 * i + 2]; x[n + i] = data[4 * i + 1]; x[2 * n + i] = data[4 * i]; }
  const out = await m.yunet.run({ input: new ort.Tensor("float32", x, [1, 3, YUNET_SIZE, YUNET_SIZE]) });
  const found = [];
  for (const stride of [8, 16, 32]) {
    const cells = YUNET_SIZE / stride, cls = out["cls_" + stride].data, obj = out["obj_" + stride].data, box = out["bbox_" + stride].data;
    for (let i = 0; i < cells * cells; i++) {
      const sure = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (sure <= YUNET_MARK) continue;
      const cx = (i % cells + box[4 * i]) * stride, cy = (Math.floor(i / cells) + box[4 * i + 1]) * stride, bw = Math.exp(box[4 * i + 2]) * stride, bh = Math.exp(box[4 * i + 3]) * stride;
      found.push({ sure, label: "face", box: [Math.max(0, (cx - bw / 2) / w), Math.max(0, (cy - bh / 2) / h), Math.min(1, (cx + bw / 2) / w), Math.min(1, (cy + bh / 2) / h)] });
    }
  }
  const kept = []; // of the boxes on one face, the surest
  for (const f of found.sort((a, b) => b.sure - a.sure)) if (!kept.some(other => overlap(other.box, f.box) >= YUNET_SAME)) kept.push(f);
  return kept;
}

/* Things from D-FINE nano's one look. Faces from where the address says (see the top of this file). */
async function find(photo, m, say) {
  const W = photo.c.width, H = photo.c.height;
  say("Finding things…"); await paint();
  const found = await lookDfine(photo, m);
  if (m.finder) {
    say("Finding faces…"); await paint();
    for (const f of await look(photo, WHOLE, m)) if (f.label === "face" && f.sure > FACE_MARK) found.push(f);
  } else if (m.yunet) {
    say("Finding faces…"); await paint();
    found.push(...await lookYunet(photo, m));
  }
  const kept = [];
  for (const f of found.sort((a, b) => b.sure - a.sure)) {
    // A box that lies mostly inside a surer box of the same kind is a part of that thing, or the same thing again.
    const part = DROP_INSIDE && f.label !== "face" && kept.some(k => k.label === f.label &&
      area([Math.max(f.box[0], k.box[0]), Math.max(f.box[1], k.box[1]), Math.min(f.box[2], k.box[2]), Math.min(f.box[3], k.box[3])]) >= INSIDE * area(f.box));
    if (!part) kept.push(f);
  }
  return kept.map(f => ({ sure: f.sure, label: f.label, box: [Math.round(f.box[0] * W), Math.round(f.box[1] * H), Math.round(f.box[2] * W), Math.round(f.box[3] * H)] }));
}

/* Drop boxes too small to make a sticker and boxes that repeat another.
   Of two nearly equal boxes the smaller wins. Biggest first in the result. */
function filterRegions(regions, W, H) {
  const kept = [];
  for (const region of [...regions].sort((a, b) => area(a.box) - area(b.box))) {
    const [l, t, r, b] = region.box;
    if (Math.min(r - l, b - t) < MIN_SIDE * BOX_SLACK || area(region.box) < MIN_SHARE * BOX_SLACK * BOX_SLACK * W * H) continue;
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

/* The head around a face box, trimmed out of the cut-out of the person it belongs to.
   `people` are finished candidates that kept their tidied see-through layer and its frame. */
function head(photo, face, people, W, H) {
  const [l, t, r, b] = face.box, w = r - l, h = b - t;
  if (Math.min(w, h) < HEAD_MIN_SIDE) return null;
  let owner = null, cover = 0;
  for (const person of people) {
    const [fl, ft, fr, fb] = person.frame, fw = fr - fl;
    const x0 = Math.max(l, fl), y0 = Math.max(t, ft), x1 = Math.min(r, fr), y1 = Math.min(b, fb);
    if (x1 <= x0 || y1 <= y0) continue;
    let filled = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (person.alpha[(y - ft) * fw + (x - fl)] > 127) filled++;
    if (filled / (w * h) > cover) { owner = person; cover = filled / (w * h); }
  }
  if (!owner || cover < HEAD_COVER) return null;
  const grown = [Math.max(0, Math.round(l - HEAD_GROW[0] * w)), Math.max(0, Math.round(t - HEAD_GROW[1] * h)),
                 Math.min(W, Math.round(r + HEAD_GROW[2] * w)), Math.min(H, Math.round(b + HEAD_GROW[3] * h))];
  const gw = grown[2] - grown[0], gh = grown[3] - grown[1], part = new Uint8ClampedArray(gw * gh);
  const [fl, ft, fr, fb] = owner.frame, fw = fr - fl;
  // Outside the person's own frame nothing was kept, so those pixels stay see-through.
  for (let y = Math.max(grown[1], ft); y < Math.min(grown[3], fb); y++) for (let x = Math.max(grown[0], fl); x < Math.min(grown[2], fr); x++) {
    part[(y - grown[1]) * gw + (x - grown[0])] = owner.alpha[(y - ft) * fw + (x - fl)];
  }
  const tidied = tidy(part, gw, gh);
  const sticker = tidied && finish(photo, grown, tidied);
  return sticker ? { label: "face", box: grown, sticker, ground: ground(tidied, grown, W, H) } : null;
}

// ---------- step 3: judge ----------

/* How good a sticker is, 0 to 1. The small judge looks at the sticker itself. */
async function judge(sticker, m) {
  const side = JUDGE_SIZE, picture = makeCanvas(side, side);
  picture.ctx.fillStyle = "rgb(128,128,128)"; // stickers are see-through; the model needs a solid picture
  picture.ctx.fillRect(0, 0, side, side);
  picture.ctx.imageSmoothingQuality = "high";
  picture.ctx.drawImage(sticker.c, 0, 0, side, side);
  const everywhere = new Float32Array(side * side).fill(2); // "the whole picture is the thing to look at"
  return squash((await m.judge.run({ picture: modelInput(picture, everywhere) })).score.data[0]);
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

async function makeStickers(file, say) {
  const started = performance.now(), times = {};
  const clock = async (name, work) => { const t = performance.now(); const out = await work(); times[name] = (times[name] || 0) + performance.now() - t; return out; };
  const photo = await loadPhoto(file);
  const m = await clock("load", () => loadModels(say));
  const W = photo.c.width, H = photo.c.height;

  const found = await clock("find", () => find(photo, m, say));
  const faces = found.filter(region => region.label === "face");
  const regions = filterRegions(found.filter(region => region.label !== "face"), W, H);

  const candidates = [];
  const cutAll = async regions => {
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
      candidates.push({ label: region.label, box: region.box, sure: region.sure, sticker, ground: ground(tidied, frame, W, H), alpha: tidied, frame });
    }
  };
  await cutAll(regions);
  // Faces: a head trimmed from its person's cut-out where there is one, else cut out the old way.
  const people = candidates.filter(candidate => candidate.label === "person"), ownerless = [], seen = [];
  for (const face of [...faces].sort((a, b) => b.sure - a.sure)) {
    if (seen.some(other => overlap(face.box, other) >= 0.5)) continue; // the same face boxed twice
    seen.push(face.box);
    const made = await clock("finish", async () => head(photo, face, people, W, H));
    if (made) candidates.push({ ...made, sure: face.sure }); else ownerless.push(face);
  }
  await cutAll(filterRegions(ownerless, W, H));

  for (let n = 0; n < candidates.length; n++) {
    say("Judging " + (n + 1) + " of " + candidates.length + "…"); await paint();
    candidates[n].score = await clock("judge", () => judge(candidates[n].sticker, m));
  }
  // Of stickers showing nearly the same part of the photo, the better one stays. "Better" is the judge's score,
  // or that score times how sure the finder was of the box: a vague box round a thing and its surroundings
  // can make a sticker the judge likes, and a sure box round the thing itself should still win.
  const worth = c => (RANK === "both" ? c.score * c.sure : c.score);
  candidates.sort((a, b) => worth(b) - worth(a));
  const unique = [], repeats = [];
  for (const candidate of candidates) {
    const repeat = unique.some(other => {
      let shared = 0, together = 0;
      for (let i = 0; i < candidate.ground.length; i++) { shared += candidate.ground[i] & other.ground[i]; together += candidate.ground[i] | other.ground[i]; }
      return together && shared / together >= SAME_STICKER;
    });
    if (repeat) repeats.push({ label: candidate.label, box: candidate.box, score: candidate.score }); else unique.push(candidate);
  }
  // Best first. The gold row is the best few the judge is happy with; the rest wait under "show more".
  unique.sort((a, b) => b.score - a.score);
  const stickers = [];
  for (const candidate of unique) {
    say("Finishing " + (stickers.length + 1) + " of " + unique.length + "…");
    const gold = candidate.score >= KEEP_SCORE && (stickers.length < GOLD_MOST || candidate.score >= GOLD_SURE);
    const blob = await clock("save", () => encode(candidate.sticker));
    const kind = blob.type === "image/webp" ? "webp" : "png";
    const name = "sticker_" + (stickers.length + 1) + "_" + candidate.label.replace(/[^a-z0-9]+/g, "_") + "." + kind;
    stickers.push({ label: candidate.label, box: candidate.box, score: candidate.score, gold, blob, name, emoji: EMOJI[candidate.label] || "" });
  }
  return { photo, width: W, height: H, found: found.length, stickers, repeats, times, seconds: (performance.now() - started) / 1000 };
}

// ---------- the page ----------

const $ = id => document.getElementById(id);
let busy = false, urls = [];

function say(text, error) { $("summary").textContent = text; $("summary").className = error ? "error" : ""; }

/* The download holds what is on show: the gold row, and the rest too once "show more" is open. */
let zipTurn = 0;
function fillZip(stickers) {
  const zipLink = $("zip"), turn = ++zipTurn;
  zipLink.hidden = true;
  if (!stickers.length) return;
  Promise.all(stickers.map(async s => ({ name: s.name, bytes: new Uint8Array(await s.blob.arrayBuffer()) }))).then(files => {
    if (turn !== zipTurn) return; // "show more" was pressed again meanwhile: a newer download is on its way
    const url = URL.createObjectURL(zip(files));
    urls.push(url); zipLink.href = url; zipLink.download = "stickers.zip"; zipLink.hidden = false;
  });
}

function showMore(result, open) {
  const gold = result.stickers.filter(s => s.gold), rest = result.stickers.length - gold.length;
  $("sheet").classList.toggle("open", open);
  $("boxes").classList.toggle("open", open);
  const more = $("more");
  more.hidden = rest === 0;
  more.textContent = open ? "Show fewer" : "Show " + rest + " more";
  more.setAttribute("aria-expanded", open);
  more.onclick = () => showMore(result, !open);
  fillZip(open ? result.stickers : gold);
}

function render(result) {
  const grid = $("grid"), boxes = $("boxes");
  grid.replaceChildren(); boxes.replaceChildren();
  urls.forEach(url => URL.revokeObjectURL(url)); urls = [];
  const gold = result.stickers.filter(s => s.gold), rest = result.stickers.length - gold.length;
  const png = result.stickers.some(s => s.blob.type !== "image/webp");
  const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");
  say(!result.stickers.length ? "No stickers found in this photo. Try one with clearer, larger things in it."
    : (gold.length ? plural(gold.length, "gold sticker") : "No gold stickers this time") + (rest ? ", " + rest + " more to look through" : "") + " · " + result.seconds.toFixed(0) + " s");
  $("note").textContent = png ? "This browser cannot save WebP, so the stickers are PNG files." : "";
  $("empty").hidden = result.stickers.length > 0;
  result.stickers.forEach((s, n) => {
    const box = document.createElement("div");
    box.className = "box" + (s.gold ? "" : " extra");
    box.style.cssText = "left:" + s.box[0] / result.width * 100 + "%;top:" + s.box[1] / result.height * 100 + "%;width:" +
      (s.box[2] - s.box[0]) / result.width * 100 + "%;height:" + (s.box[3] - s.box[1]) / result.height * 100 + "%";
    const tag = document.createElement("i"); tag.textContent = n + 1; box.append(tag); boxes.append(box);

    const url = URL.createObjectURL(s.blob); urls.push(url);
    const card = document.createElement("div");
    card.className = "sticker in" + (s.gold ? " gold" : " extra");
    card.style.setProperty("--tilt", ((n * 37) % 9 - 4) + "deg"); card.style.setProperty("--n", n);
    const art = document.createElement("a"); art.className = "art"; art.download = s.name; art.href = url; art.title = "Tap to save";
    const num = document.createElement("span"); num.className = "num"; num.textContent = n + 1;
    const img = document.createElement("img"); img.src = url; img.alt = s.label + " sticker";
    art.append(num, img);
    const name = document.createElement("div"); name.className = "name"; name.textContent = (s.emoji + " " + s.label).trim();
    const meta = document.createElement("div"); meta.className = "meta";
    const meter = document.createElement("span"); meter.className = "meter"; meter.title = "Judge score " + s.score.toFixed(2);
    const fill = document.createElement("b"); fill.style.width = Math.round(s.score * 100) + "%"; meter.append(fill);
    const score = document.createElement("span"); score.textContent = "judge " + s.score.toFixed(2);
    const size = document.createElement("span"); size.textContent = Math.round(s.blob.size / 1000) + " KB";
    meta.append(meter, score, size);
    card.append(art, name, meta); grid.append(card);
    const light = on => { card.classList.toggle("lit", on); box.classList.toggle("lit", on); };
    for (const el of [card, box]) { el.onmouseenter = () => light(true); el.onmouseleave = () => light(false); }
  });
  // With no gold sticker there is nothing to hold back for: show everything.
  showMore(result, gold.length === 0);
}

async function make(file) {
  if (busy || !file) return null;
  busy = true;
  $("grid").replaceChildren(); $("boxes").replaceChildren(); $("zip").hidden = true; $("more").hidden = true; $("empty").hidden = true; $("note").textContent = "";
  $("frame").classList.add("busy");
  try {
    const result = await makeStickers(file, text => say(text));
    $("photo").src = result.photo.c.toDataURL("image/jpeg", 0.85); $("photo").hidden = false; $("invite").hidden = true;
    render(result);
    // Test copy only: how long each step took on this device, to read off a phone.
    const s = key => ((result.times[key] || 0) / 1000).toFixed(1);
    $("timing").textContent = "This photo: " + result.seconds.toFixed(1) + " s in all. Loading the models " + s("load") + " s (only the first time), finding " + s("find") +
      " s, cutting out " + s("cut") + " s, judging " + s("judge") + " s, finishing and saving " + ((+s("finish")) + (+s("save"))).toFixed(1) + " s. " +
      result.found + " boxes, " + result.stickers.length + " stickers. Processor threads: " + ort.env.wasm.numThreads + (self.crossOriginIsolated ? "" : " (this address is not a secure one, so only one can be used)") + ". Faces from: " + FACES + ". Pass mark " + DFINE_MARK + ", repeats by " + RANK + ", boxes inside a surer one " + (DROP_INSIDE ? "dropped" : "kept") + ".";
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
}

window.HiddenStickers = { make };
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
