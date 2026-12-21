/* Every exam photo through D-FINE nano in the browser, shrunk to 640 x 640 in several ways.
   The guesses go back to the local server (recall.py), which marks them against the true boxes. */
const SIDE = 640, KEEP = 0.05, QUERIES = 300, KINDS = 80;
const log = text => { document.getElementById("log").textContent = text; };
const squash = v => 1 / (1 + Math.exp(-v));

function makeCanvas(width, height) {
  const c = document.createElement("canvas");
  c.width = width; c.height = height;
  return { c, ctx: c.getContext("2d", { willReadFrequently: true }) };
}

/* The ways to shrink. Each gives SIDE x SIDE pixels as red, green, blue, see-through bytes. */
const WAYS = {
  // One drawImage call, the browser's best smoothing.
  "canvas, high": bitmap => { const k = makeCanvas(SIDE, SIDE); k.ctx.imageSmoothingEnabled = true; k.ctx.imageSmoothingQuality = "high"; k.ctx.drawImage(bitmap, 0, 0, SIDE, SIDE); return k.ctx.getImageData(0, 0, SIDE, SIDE).data; },
  // The same with the browser's plainest smoothing.
  "canvas, low": bitmap => { const k = makeCanvas(SIDE, SIDE); k.ctx.imageSmoothingEnabled = true; k.ctx.imageSmoothingQuality = "low"; k.ctx.drawImage(bitmap, 0, 0, SIDE, SIDE); return k.ctx.getImageData(0, 0, SIDE, SIDE).data; },
  // As site/app.js shrinks for its own models: in steps of at most half.
  "canvas, in steps as the app does": bitmap => {
    let cur = bitmap, cw = bitmap.width, ch = bitmap.height;
    for (;;) {
      const nw = Math.max(SIDE, Math.ceil(cw / 2)), nh = Math.max(SIDE, Math.ceil(ch / 2));
      const next = makeCanvas(nw, nh);
      next.ctx.imageSmoothingEnabled = true; next.ctx.imageSmoothingQuality = "high";
      next.ctx.drawImage(cur, 0, 0, cw, ch, 0, 0, nw, nh);
      if (nw === SIDE && nh === SIDE) return next.ctx.getImageData(0, 0, SIDE, SIDE).data;
      cur = next.c; cw = nw; ch = nh;
    }
  },
  // Our own sums, the way Python's picture library (Pillow, "bilinear") shrinks: each new pixel is a
  // weighted average of the old pixels around its place, the weights falling off in a straight line.
  "our own sums, as Python does": bitmap => {
    const full = makeCanvas(bitmap.width, bitmap.height);
    full.ctx.drawImage(bitmap, 0, 0);
    return likePython(full.ctx.getImageData(0, 0, bitmap.width, bitmap.height).data, bitmap.width, bitmap.height, SIDE, SIDE);
  },
};

function weights(from, to) {
  const scale = from / to, spread = Math.max(scale, 1), out = [];
  for (let i = 0; i < to; i++) {
    const centre = (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(centre - spread + 0.5)), last = Math.min(from, Math.trunc(centre + spread + 0.5));
    const w = []; let sum = 0;
    for (let x = first; x < last; x++) { const d = Math.abs((x - centre + 0.5) / spread), v = d < 1 ? 1 - d : 0; w.push(v); sum += v; }
    out.push({ first, w: w.map(v => v / sum) });
  }
  return out;
}
function likePython(data, width, height, newWidth, newHeight) {
  const across = weights(width, newWidth), down = weights(height, newHeight);
  const mid = new Uint8ClampedArray(newWidth * height * 4), out = new Uint8ClampedArray(newWidth * newHeight * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < newWidth; x++) {
    const { first, w } = across[x];
    for (let c = 0; c < 3; c++) { let s = 0; for (let k = 0; k < w.length; k++) s += data[4 * (y * width + first + k) + c] * w[k]; mid[4 * (y * newWidth + x) + c] = Math.round(s); }
  }
  for (let y = 0; y < newHeight; y++) { const { first, w } = down[y];
    for (let x = 0; x < newWidth; x++) for (let c = 0; c < 3; c++) { let s = 0; for (let k = 0; k < w.length; k++) s += mid[4 * ((first + k) * newWidth + x) + c] * w[k]; out[4 * (y * newWidth + x) + c] = Math.round(s); }
  }
  return out;
}

function tensor(bytes) {
  const n = SIDE * SIDE, data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) data[c * n + i] = bytes[4 * i + c] / 255;
  return new ort.Tensor("float32", data, [1, 3, SIDE, SIDE]);
}
function guesses(out) {
  const scores = out.scores.data, boxes = out.boxes.data, found = [];
  for (let q = 0; q < QUERIES; q++) {
    let kind = 0;
    for (let k = 1; k < KINDS; k++) if (scores[q * KINDS + k] > scores[q * KINDS + kind]) kind = k;
    const sure = squash(scores[q * KINDS + kind]);
    if (sure > KEEP) found.push([+sure.toFixed(4), kind, +boxes[4 * q].toFixed(4), +boxes[4 * q + 1].toFixed(4), +boxes[4 * q + 2].toFixed(4), +boxes[4 * q + 3].toFixed(4)]);
  }
  return found;
}

(async () => {
  const report = { agent: navigator.userAgent, isolated: self.crossOriginIsolated, ways: Object.keys(WAYS), ms: {} };
  try {
    ort.env.wasm.wasmPaths = new URL("/ort/", location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    report.threads = ort.env.wasm.numThreads;
    const files = await (await fetch("/list.json")).json();
    const session = await ort.InferenceSession.create(new Uint8Array(await (await fetch("/models/dfine_n_640_32.onnx")).arrayBuffer()), { executionProviders: ["wasm"] });
    for (const way of report.ways) report.ms[way] = 0;
    for (let n = 0; n < files.length; n++) {
      const bitmap = await createImageBitmap(await (await fetch("/photos/" + files[n])).blob());
      const row = { file: files[n], width: bitmap.width, height: bitmap.height, guesses: {} };
      for (const way of report.ways) {
        const t = performance.now();
        const bytes = WAYS[way](bitmap);
        report.ms[way] += performance.now() - t;
        row.guesses[way] = guesses(await session.run({ picture: tensor(bytes) }));
      }
      await fetch("/guesses?n=" + n, { method: "POST", body: JSON.stringify(row) });
      if (n % 10 === 0) log("photo " + (n + 1) + " of " + files.length);
    }
    for (const way of report.ways) report.ms[way] /= files.length;
  } catch (problem) { report.error = String(problem); report.stack = problem && problem.stack; }
  await fetch("/report?name=recall", { method: "POST", body: JSON.stringify(report) });
  log("done");
})();
