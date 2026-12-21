/* How long does each way of finding faces take in the browser? Only the models are timed here
   (with the shrinking of the photo); how many faces each finds is counted in Python (scripts/diagnostics/faces.py). */
const log = text => { document.getElementById("log").textContent += text + "\n"; };
function shrunk(bitmap, width, height, side) {
  const c = document.createElement("canvas");
  c.width = c.height = side;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  return ctx.getImageData(0, 0, side, side).data;
}
(async () => {
  const report = { agent: navigator.userAgent, isolated: self.crossOriginIsolated, ways: {} };
  try {
    ort.env.wasm.wasmPaths = new URL("/ort/", location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    report.threads = ort.env.wasm.numThreads;
    const files = await (await fetch("/list.json")).json();
    const ways = {
      // YuNet: the photo fitted into 640 x 640 without stretching, blue-green-red, 0..255.
      "YuNet, one look at 640 px": { url: "/models/face/face_detection_yunet_2023mar.onnx", input: "input", side: 640,
        tensor: bitmap => { const k = 640 / Math.max(bitmap.width, bitmap.height), d = shrunk(bitmap, Math.round(bitmap.width * k), Math.round(bitmap.height * k), 640), n = 640 * 640, x = new Float32Array(3 * n);
          for (let i = 0; i < n; i++) { x[i] = d[4 * i + 2]; x[n + i] = d[4 * i + 1]; x[2 * n + i] = d[4 * i]; } return new ort.Tensor("float32", x, [1, 3, 640, 640]); } },
      // Our own finder: the whole photo squeezed to 224 x 224, as site/app.js feeds it.
      "our finder, one look at 224 px": { url: "/site/models/finder.onnx", input: "picture", side: 224,
        tensor: bitmap => { const d = shrunk(bitmap, 224, 224, 224), n = 224 * 224, x = new Float32Array(3 * n);
          for (let i = 0; i < n; i++) { x[i] = d[4 * i] / 63.75 - 2; x[n + i] = d[4 * i + 1] / 63.75 - 2; x[2 * n + i] = d[4 * i + 2] / 63.75 - 2; } return new ort.Tensor("float32", x, [1, 3, 224, 224]); } },
    };
    for (const [name, way] of Object.entries(ways)) {
      const entry = report.ways[name] = { ms: [] };
      const bytes = new Uint8Array(await (await fetch(way.url)).arrayBuffer());
      entry.megabytes = bytes.length / 1e6;
      let t = performance.now();
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      entry.startMs = performance.now() - t;
      for (let n = -1; n < files.length; n++) {  // the first run is a warm-up and is not counted
        const bitmap = await createImageBitmap(await (await fetch("/photos/" + files[Math.max(n, 0)])).blob());
        t = performance.now();
        await session.run({ [way.input]: way.tensor(bitmap) });
        if (n >= 0) entry.ms.push(performance.now() - t);
      }
      log(name + ": " + entry.megabytes.toFixed(2) + " MB, starts in " + entry.startMs.toFixed(0) + " ms");
    }
  } catch (problem) { report.error = String(problem); report.stack = problem && problem.stack; log("ERROR " + problem); }
  await fetch("/report?name=faces", { method: "POST", body: JSON.stringify(report) });
  log("done");
})();
