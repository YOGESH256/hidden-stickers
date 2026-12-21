/* Runs D-FINE nano on the 20 test photos with ONNX Runtime Web (WASM), the way the app runs its models,
   and sends what it got, with timings, back to the local server (scripts/diagnostics/dfine_browser/check.py). */
const SIDE = 640, KEEP = 0.05, QUERIES = 300, KINDS = 80;
const log = text => { document.getElementById("log").textContent += text + "\n"; };
const squash = v => 1 / (1 + Math.exp(-v));

/* The model's 300 guesses, those at least KEEP sure of their best kind: [sureness, kind, centre x, centre y, width, height]. */
function guesses(out) {
  const scores = out.scores.data, boxes = out.boxes.data, found = [];
  for (let q = 0; q < QUERIES; q++) {
    let kind = 0;
    for (let k = 1; k < KINDS; k++) if (scores[q * KINDS + k] > scores[q * KINDS + kind]) kind = k;
    const sure = squash(scores[q * KINDS + kind]);
    if (sure > KEEP) found.push([sure, kind, boxes[4 * q], boxes[4 * q + 1], boxes[4 * q + 2], boxes[4 * q + 3]]);
  }
  return found;
}

/* 640 x 640 red-green-blue bytes -> the numbers the model reads: three planes, 0..1. */
function tensor(bytes, step) {
  const n = SIDE * SIDE, data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) data[c * n + i] = bytes[step * i + c] / 255;
  return new ort.Tensor("float32", data, [1, 3, SIDE, SIDE]);
}

(async () => {
  const report = { agent: navigator.userAgent, cores: navigator.hardwareConcurrency, isolated: self.crossOriginIsolated, models: {} };
  try {
    ort.env.wasm.wasmPaths = new URL("/ort/", location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1; // as site/app.js sets it
    report.threads = ort.env.wasm.numThreads;
    const files = await (await fetch("/list.json")).json();
    for (const name of ["dfine_n_640.onnx", "dfine_n_640_32.onnx"]) {
      const entry = report.models[name] = { photos: [] };
      let t = performance.now();
      const bytes = new Uint8Array(await (await fetch("/models/" + name)).arrayBuffer());
      entry.megabytes = bytes.length / 1e6;
      t = performance.now();
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      entry.startMs = performance.now() - t;
      t = performance.now();
      await session.run({ picture: tensor(new Uint8Array(SIDE * SIDE * 3), 3) });
      entry.firstRunMs = performance.now() - t;
      log(name + ": " + entry.megabytes.toFixed(1) + " MB, started in " + entry.startMs.toFixed(0) + " ms, first run " + entry.firstRunMs.toFixed(0) + " ms");
      for (let n = 0; n < files.length; n++) {
        const photo = { file: files[n] };
        // A: the very same pixels PyTorch is given (resized in Python), so only the model and its runtime differ.
        const same = new Uint8Array(await (await fetch("/inputs/" + n + ".bin")).arrayBuffer());
        t = performance.now();
        const x = tensor(same, 3);
        photo.tensorMs = performance.now() - t;
        t = performance.now();
        const out = await session.run({ picture: x });
        photo.runMs = performance.now() - t;
        photo.samePixels = guesses(out);
        // B: the browser's own way, from the photo file: decode, shrink on a canvas, run.
        t = performance.now();
        const bitmap = await createImageBitmap(await (await fetch("/photos/" + files[n])).blob());
        photo.width = bitmap.width; photo.height = bitmap.height;
        photo.decodeMs = performance.now() - t;
        t = performance.now();
        const canvas = document.createElement("canvas");
        canvas.width = canvas.height = SIDE;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
        ctx.drawImage(bitmap, 0, 0, SIDE, SIDE);
        const own = tensor(ctx.getImageData(0, 0, SIDE, SIDE).data, 4);
        photo.shrinkMs = performance.now() - t;
        t = performance.now();
        const out2 = await session.run({ picture: own });
        photo.ownRunMs = performance.now() - t;
        photo.ownPixels = guesses(out2);
        entry.photos.push(photo);
        log("  " + files[n] + ": run " + photo.runMs.toFixed(0) + " ms; from the file: shrink " + photo.shrinkMs.toFixed(0) + " ms + run " + photo.ownRunMs.toFixed(0) + " ms");
      }
    }
  } catch (problem) { report.error = String(problem); report.stack = problem && problem.stack; log("ERROR " + problem); }
  await fetch("/report?name=dfine", { method: "POST", body: JSON.stringify(report) });
  log("done");
})();
