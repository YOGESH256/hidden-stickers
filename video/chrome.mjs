// Drives a headless Chrome over its own debugging socket. No packages: needs Node 22 or newer.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

export async function open(url, { width, height, scale = 1 }) {
  const profile = mkdtempSync(join(tmpdir(), "sticker-video-"));
  const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", "--user-data-dir=" + profile, "--no-first-run",
    "--hide-scrollbars", "--force-color-profile=srgb", "--allow-file-access-from-files", "--blink-settings=preferredColorScheme=1", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const browser = await new Promise((done, fail) => {
    let text = "";
    chrome.stderr.on("data", d => { text += d; const m = text.match(/ws:\/\/\S+/); if (m) done(m[0]); });
    chrome.on("exit", () => fail(new Error("Chrome stopped: " + text)));
  });
  const port = new URL(browser).port;
  const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === "page");
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise(done => { socket.onopen = done; });
  let id = 0;
  const waiting = new Map(), listeners = new Map();
  socket.onmessage = event => {
    const m = JSON.parse(event.data);
    if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); m.error ? w.fail(new Error(JSON.stringify(m.error))) : w.done(m.result); }
    else (listeners.get(m.method) || []).forEach(f => f(m.params));
  };
  const send = (method, params = {}) => new Promise((done, fail) => { waiting.set(++id, { done, fail }); socket.send(JSON.stringify({ id, method, params })); });
  const on = (method, f) => listeners.set(method, [...(listeners.get(method) || []), f]);
  const run = async code => {
    const r = await send("Runtime.evaluate", { expression: code, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  await send("Page.enable"); await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: false });
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
  const loaded = new Promise(done => on("Page.loadEventFired", done));
  await send("Page.navigate", { url }); await loaded;
  const close = async () => {
    const gone = new Promise(done => chrome.once("exit", done));
    socket.close(); chrome.kill(); await gone;
    rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  };
  return { send, on, run, close };
}
