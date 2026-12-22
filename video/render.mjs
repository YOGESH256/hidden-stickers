// Draws the video and joins it with the voice.
//   node video/render.mjs runs/video                     the whole video: runs/video/hidden_stickers.mp4
//   node video/render.mjs runs/video --at 2,9.5,30       single pictures only, for looking at: runs/video/look/
import { spawn, spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { open } from "./chrome.mjs";
const here = dirname(fileURLToPath(import.meta.url)), out = resolve(process.argv[2]), FPS = 30, WORKERS = 4;
const read = f => JSON.parse(readFileSync(join(out, f), "utf8"));
const found = {};
for (const n of readdirSync(join(out, "found"))) if (existsSync(join(out, "found", n, "result.json"))) found[n] = read(`found/${n}/result.json`);
const timing = read("voice/timing.json");
writeFileSync(join(out, "data.js"), "const DATA = " + JSON.stringify({ timing, film: read("film/film.json"), found }) + ";");
copyFileSync(join(here, "stage.html"), join(out, "stage.html"));
const stage = async () => { const p = await open("file://" + join(out, "stage.html"), { width: 1080, height: 1080 }); await p.run("window.ready"); return p; };
const shoot = async (p, t) => {
  await p.run(`draw(${t}); new Promise(d => requestAnimationFrame(() => d(1)))`);
  return Buffer.from((await p.send("Page.captureScreenshot", { format: "jpeg", quality: 95, optimizeForSpeed: true })).data, "base64");
};

const at = process.argv.indexOf("--at");
if (at > 0) {
  const p = await stage(); rmSync(join(out, "look"), { recursive: true, force: true }); mkdirSync(join(out, "look"));
  for (const t of process.argv[at + 1].split(",")) writeFileSync(join(out, "look", t.padStart(5, "0") + ".jpg"), await shoot(p, +t));
  await p.close(); process.exit(0);
}

const total = Math.round(timing.seconds * FPS), began = Date.now(), share = Math.ceil(total / WORKERS);
let sounds;
await Promise.all([...Array(WORKERS).keys()].map(async w => {
  const p = await stage(); if (!w) sounds = await p.run("window.sounds");
  const enc = spawn("ffmpeg", ["-v", "error", "-y", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", join(out, `part${w}.mp4`)], { stdio: ["pipe", "inherit", "inherit"] });
  for (let n = w * share; n < Math.min(total, (w + 1) * share); n++) if (!enc.stdin.write(await shoot(p, n / FPS))) await new Promise(d => enc.stdin.once("drain", d));
  enc.stdin.end(); await new Promise(d => enc.on("close", d)); await p.close();
}));
writeFileSync(join(out, "parts.txt"), [...Array(WORKERS).keys()].map(w => `file 'part${w}.mp4'`).join("\n"));

// The two little sounds are made here: a short falling tone (pop) and a softer, lower one (tap).
const RATE = 48000, bed = new Float32Array(Math.ceil(timing.seconds * RATE));
for (const [kind, from] of sounds) {
  const [high, low, long, loud] = kind === "pop" ? [900, 420, .09, .16] : [420, 260, .06, .11];
  let phase = 0;
  for (let i = 0; i < long * RATE; i++) { const k = i / (long * RATE); phase += 2 * Math.PI * (low + (high - low) * (1 - k) ** 2) / RATE; const j = Math.round(from * RATE) + i; if (j < bed.length) bed[j] += Math.sin(phase) * loud * (1 - k) ** 2 * Math.min(1, i / 60); }
}
writeFileSync(join(out, "sounds.f32"), Buffer.from(bed.buffer));
const r = spawnSync("ffmpeg", ["-v", "error", "-y", "-f", "concat", "-i", join(out, "parts.txt"), "-i", join(out, "voice/voice.wav"), "-f", "f32le", "-ar", String(RATE), "-ac", "1", "-i", join(out, "sounds.f32"),
  "-filter_complex", "[1]aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[v];[v][2]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.89,aformat=channel_layouts=stereo[a]", "-map", "0:v", "-map", "[a]",
  "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "160k", "-t", String(timing.seconds), join(out, "hidden_stickers.mp4")], { stdio: "inherit" });
if (r.status) process.exit(r.status);
for (const f of ["parts.txt", "sounds.f32", ...[...Array(WORKERS).keys()].map(w => `part${w}.mp4`)]) rmSync(join(out, f));
console.log(`${total} frames in ${((Date.now() - began) / 1000).toFixed(0)} s: ${join(out, "hidden_stickers.mp4")}`);
process.exit(0); // the finished helpers can keep Node waiting otherwise
