// Films the real app: a photo is dragged onto the page and the app does the rest, at its real speed.
//   node video/film_app.mjs URL OUT PHOTO
// Writes OUT/0001.jpg ... and OUT/film.json (time of each frame, and of the drop and the finish, in seconds).
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { open } from "./chrome.mjs";
const [url, out, photo] = process.argv.slice(2);
rmSync(out, { recursive: true, force: true }); mkdirSync(out, { recursive: true });
const page = await open(url, { width: 1100, height: 1000, scale: 1.8 });
// Load the models first (another photo), then put the page back as a visitor finds it.
await page.run(`(async () => {
  const get = async n => new File([await (await fetch('/photos/' + n)).blob()], n);
  await HiddenStickers.make(await get('cat.jpg'));
  window.shot = await get('${photo}');
  const $ = id => document.getElementById(id);
  $('grid').replaceChildren(); $('boxes').replaceChildren(); $('photo').hidden = true; $('photo').removeAttribute('src'); $('invite').hidden = false;
  $('zip').hidden = true; $('more').hidden = true; $('empty').hidden = false; $('summary').textContent = ''; scrollTo(0, 0);
  await new Promise(d => setTimeout(d, 700)); // let the clean page reach the screen before filming starts
})()`);
const frames = [];
page.on("Page.screencastFrame", f => {
  const file = String(frames.length + 1).padStart(4, "0") + ".jpg";
  writeFileSync(`${out}/${file}`, Buffer.from(f.data, "base64"));
  frames.push({ file, at: f.metadata.timestamp });
  page.send("Page.screencastFrameAck", { sessionId: f.sessionId });
});
await page.send("Page.startScreencast", { format: "jpeg", quality: 92, everyNthFrame: 1 });
const marks = await page.run(`(async () => {
  const wait = ms => new Promise(d => setTimeout(d, ms)), drop = document.getElementById('drop');
  const hand = document.createElement('div');
  hand.style.cssText = 'position:fixed;left:0;top:0;z-index:99;pointer-events:none;will-change:transform;transform:translate(760px,1010px)';
  const src = URL.createObjectURL(shot);
  hand.innerHTML = '<img src="' + src + '" style="width:210px;border:6px solid #fff;border-radius:6px;box-shadow:0 14px 30px rgb(31 27 22/.35);transform:rotate(3deg);display:block">' +
    '<svg width="38" height="46" viewBox="0 0 24 29" style="position:absolute;left:104px;top:78px;filter:drop-shadow(0 2px 2px rgb(0 0 0/.35))"><path d="M2 1 L2 22 L7.5 17 L11 25.5 L15 24 L11.5 15.5 L19 15 Z" fill="#111" stroke="#fff" stroke-width="1.6"/></svg>';
  const clean = Date.now() / 1000;
  document.body.append(hand);
  await hand.querySelector('img').decode();
  const spot = drop.getBoundingClientRect(), to = [spot.left + spot.width / 2 - 105, spot.top + spot.height / 2 - 70], from = [760, 1010];
  hand.style.transform = 'translate(' + from[0] + 'px,' + from[1] + 'px)';
  await wait(300);
  const files = new DataTransfer(); files.items.add(shot);
  const tell = kind => drop.dispatchEvent(new DragEvent(kind, { dataTransfer: files, bubbles: true, cancelable: true }));
  const begin = performance.now(), long = 1300;
  await new Promise(done => { const step = now => {
    const k = Math.min(1, (now - begin) / long), e = k < .5 ? 4 * k ** 3 : 1 - (-2 * k + 2) ** 3 / 2;
    hand.style.transform = 'translate(' + (from[0] + (to[0] - from[0]) * e) + 'px,' + (from[1] + (to[1] - from[1]) * e - Math.sin(e * Math.PI) * 60) + 'px)';
    if (e > .75) tell('dragover');
    k < 1 ? requestAnimationFrame(step) : done();
  }; requestAnimationFrame(step); });
  await wait(250);
  const dropped = Date.now() / 1000;
  tell('drop'); hand.remove();
  while (!document.querySelector('#grid .sticker') || document.getElementById('zip').hidden) await wait(30);
  const finished = Date.now() / 1000;
  await wait(1800);
  return { clean, dropped, finished, summary: document.getElementById('summary').textContent, stickers: document.querySelectorAll('.sticker.gold').length };
})()`);
await page.send("Page.stopScreencast");
const sheet = await page.run(`(() => { const r = e => { const b = document.querySelector(e).getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; }; return { sheet: r('#sheet'), drop: r('#drop'), local: r('.local') }; })()`);
await page.close();
// Anything filmed before the page was clean is left out; the last such picture is the clean page itself.
while (frames.length > 1 && frames[1].at <= marks.clean) frames.shift();
const zero = frames[0].at;
writeFileSync(`${out}/film.json`, JSON.stringify({ width: 1100, height: 1000, dropped: marks.dropped - zero, finished: marks.finished - zero, summary: marks.summary, ...sheet, frames: frames.map(f => [f.file, +(f.at - zero).toFixed(3)]) }));
console.log(frames.length, "frames over", (frames.at(-1).at - zero).toFixed(1), "s | dropped at", (marks.dropped - zero).toFixed(2), "finished at", (marks.finished - zero).toFixed(2), "|", marks.summary, "|", marks.stickers, "gold |", JSON.stringify(sheet));
