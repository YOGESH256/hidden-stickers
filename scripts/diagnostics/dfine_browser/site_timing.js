/* Added to an app page by check.py's server: runs the same 20 photos through that app, unchanged,
   and reports how long each step took. In the live app the finder is ours, in app mode (five looks at 224 px). */
(async () => {
  const report = { agent: navigator.userAgent, isolated: self.crossOriginIsolated, photos: [] };
  try {
    const files = await (await fetch("/list.json")).json();
    for (const name of [files[0], ...files]) {  // the first photo twice: its first run also loads the models
      const blob = await (await fetch("/photos/" + name)).blob();
      const result = await HiddenStickers.make(new File([blob], name, { type: "image/jpeg" }));
      report.photos.push({ file: name, times: result.times, seconds: result.seconds, found: result.found, stickers: result.stickers.length });
    }
    report.threads = ort.env.wasm.numThreads;
    report.photos.shift();
  } catch (problem) { report.error = String(problem); report.stack = problem && problem.stack; }
  await fetch("/report?name=" + (new URLSearchParams(location.search).get("as") || "site"), { method: "POST", body: JSON.stringify(report) });
})();
