// Runs photos through the real app and saves what it finds:  node video/try_photos.mjs URL OUT name...
import { mkdirSync, writeFileSync } from "node:fs";
import { open } from "./chrome.mjs";
const [url, out, ...names] = process.argv.slice(2);
const page = await open(url, { width: 900, height: 900 });
for (const name of names) {
  const r = await page.run(`(async () => {
    const blob = await (await fetch('/photos/${name}.jpg')).blob();
    const r = await HiddenStickers.make(new File([blob], '${name}.jpg'));
    const data = b => new Promise(d => { const f = new FileReader(); f.onload = () => d(f.result); f.readAsDataURL(b); });
    return { width: r.width, height: r.height, seconds: r.seconds, found: r.found, stickers: await Promise.all(r.stickers.map(async s => ({ label: s.label, box: s.box, score: s.score, gold: s.gold, size: s.blob.size, data: await data(s.blob) }))) };
  })()`);
  mkdirSync(`${out}/${name}`, { recursive: true });
  r.stickers.forEach((s, n) => { s.file = `${n + 1}.webp`; writeFileSync(`${out}/${name}/${s.file}`, Buffer.from(s.data.split(",")[1], "base64")); delete s.data; });
  writeFileSync(`${out}/${name}/result.json`, JSON.stringify(r, null, 1));
  console.log(name, r.width + "x" + r.height, r.seconds.toFixed(1) + " s |", r.stickers.map(s => `${s.gold ? "*" : ""}${s.label} ${s.score.toFixed(2)}`).join(", "));
}
await page.close();
