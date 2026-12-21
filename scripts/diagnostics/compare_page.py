"""A page for marking, photo by photo, which of two versions of the app makes the better stickers.

    PYTHONPATH=. python scripts/diagnostics/compare_page.py --photos FOLDER --other OTHER_SITE_FOLDER

"live" is the app in site/. "test" is another copy of it in OTHER_SITE_FOLDER: a changed copy to try,
or an older version (git worktree add ../old <commit>, then --other ../old/site, with its models/ and
ort/ folders filled in). In December 2026 this compared the app with our own finder against a copy
with D-FINE nano and YuNet; the copy won and became site/.

Every photo in FOLDER is run through both apps in headless Chrome, each served from this
computer only. The result is ONE file, runs/dfine_test/compare/index.html, with the photos
and stickers inside it. Open it in a browser:

  - For each photo the two results are shown as A and B. Which app is A changes from photo
    to photo and is not shown, so the marking is not swayed by knowing.
  - Mark each photo, then press "Save my marks": a file marks.json is downloaded, which also
    says which side was which.

The page holds your photos. It is written under runs/, which is not kept in git, and nothing
is uploaded anywhere.
"""
import argparse
import base64
import html
import io
import json
import random
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from cutout import data

sys.path.insert(0, str(data.ROOT / "scripts"))
import serve_site  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = data.ROOT / "runs" / "dfine_test" / "compare"
APPS = {"live": (data.ROOT / "site", 8014)}  # "test" is added from --other


def reports(app: str, photos: list[Path], query: str, wait: int) -> dict[str, dict]:
    """Run every photo through one app; what the app itself reports for each."""
    site, port = APPS[app]
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "photos").mkdir()
        for n, photo in enumerate(photos):  # plain names: the server only hands out simple file names
            (folder / "photos" / f"photo_{n}.jpg").write_bytes(photo.read_bytes())
        handler = type("Handler", (serve_site.Handler,), {"test_dir": folder, "site": site})
        server = ThreadingHTTPServer(("127.0.0.1", port), partial(handler, directory=str(site)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for n, photo in enumerate(photos):
            report = folder / f"report_photo_{n}.jpg.json"
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:  # the browser may still be tidying its own files
                chrome = subprocess.Popen([CHROME, "--headless=new", "--no-first-run", f"--user-data-dir={profile}", "--window-size=1280,1000",
                                           f"http://127.0.0.1:{port}/?test=photo_{n}.jpg" + ("&" + query if query else "")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                started = time.time()
                while time.time() - started < wait and not report.exists():
                    time.sleep(1)
                time.sleep(1)
                chrome.terminate()
                chrome.wait()
            out[photo.name] = json.loads(report.read_text()) if report.exists() else {"error": f"no answer after {wait} s"}
            got = out[photo.name]
            print(f"  {app:<5} {photo.name}: " + (got["error"] if "error" in got else f"{sum(s['gold'] for s in got['stickers'])} gold, {len(got['stickers'])} in all, {got['seconds']:.1f} s"), flush=True)
        server.shutdown()
        server.server_close()
    return out


def small(photo: Path, longest: int = 720) -> str:
    with Image.open(photo) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((longest, longest), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def side(report: dict) -> str:
    if "error" in report:
        return f'<p class="none">This app failed on this photo: {html.escape(str(report["error"]))}</p>'
    gold = [s for s in report["stickers"] if s["gold"]]
    rest = [s for s in report["stickers"] if not s["gold"]]
    tile = lambda s: f'<figure><img src="{s["data"]}" alt=""><figcaption>{html.escape(s["label"])}</figcaption></figure>'
    parts = ['<p class="row">Shown first (the gold row)</p>', f'<div class="gold">{"".join(tile(s) for s in gold)}</div>' if gold else '<p class="none">No gold stickers: the app shows all of the ones below at once.</p>']
    if rest:
        parts += [f'<p class="row">{"Also made" if not gold else "Behind “show more”"} ({len(rest)})</p>', f'<div class="rest">{"".join(tile(s) for s in rest)}</div>']
    if not gold and not rest:
        parts = ['<p class="none">No stickers at all.</p>']
    return "".join(parts)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which app makes the better stickers?</title>
<style>
body { font: 15px/1.5 system-ui, sans-serif; margin: 0; background: #f3f1ec; color: #222; }
main { max-width: 1280px; margin: 0 auto; padding: 24px 16px 120px; }
h1 { font-size: 22px; margin: 0 0 4px; } .lead { margin: 0 0 20px; color: #555; }
section { background: #fff; border-radius: 12px; padding: 16px; margin: 0 0 24px; box-shadow: 0 1px 3px #0002; }
section h2 { font-size: 16px; margin: 0 0 10px; }
.photo { max-width: 100%; max-height: 420px; border-radius: 8px; display: block; margin: 0 auto 14px; }
.sides { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 800px) { .sides { grid-template-columns: 1fr; } }
.side { border: 2px solid #ddd; border-radius: 10px; padding: 10px; }
.side h3 { margin: 0 0 6px; font-size: 18px; }
.row { margin: 8px 0 4px; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: #777; }
.gold, .rest { display: flex; flex-wrap: wrap; gap: 8px; }
figure { margin: 0; text-align: center; font-size: 12px; color: #666; }
figure img { display: block; background: repeating-conic-gradient(#d8d8d8 0 25%, #efefef 0 50%) 0 0 / 20px 20px; border-radius: 8px; }
.gold img { width: 150px; height: 150px; } .rest img { width: 90px; height: 90px; opacity: .85; }
.none { color: #888; font-style: italic; margin: 6px 0; }
.mark { margin: 14px 0 0; display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center; }
.mark label { cursor: pointer; padding: 6px 10px; border: 1px solid #ccc; border-radius: 8px; background: #fafafa; }
.mark input[type=text] { flex: 1 1 260px; padding: 7px 9px; border: 1px solid #ccc; border-radius: 8px; font: inherit; }
.who { display: none; font-size: 12px; color: #a33; margin-left: 8px; } body.revealed .who { display: inline; }
.bar { position: fixed; left: 0; right: 0; bottom: 0; background: #222; color: #fff; padding: 12px 16px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
.bar button { font: inherit; padding: 8px 14px; border-radius: 8px; border: 0; cursor: pointer; }
.bar .save { background: #f6c945; font-weight: 600; } .bar span { flex: 1; }
</style></head><body><main>
<h1>Which app makes the better stickers?</h1>
<p class="lead">__COUNT__ photos. For each one, two apps made stickers: they are shown as A and B. Which app is A changes from photo to photo and is not shown.
Look at what would be shown first (the gold row), then mark the photo. Your marks are kept in this browser as you go. Nothing is uploaded.</p>
__SECTIONS__
</main>
<div class="bar"><span id="done"></span><button class="save" id="save">Save my marks (downloads marks.json)</button><button id="reveal">Show which app is which</button></div>
<script>
const KEY = "__KEY__", sides = __SIDES__;
const marks = JSON.parse(localStorage.getItem(KEY) || "{}");
const count = () => { document.getElementById("done").textContent = Object.values(marks).filter(m => m.choice).length + " of " + Object.keys(sides).length + " photos marked"; };
document.querySelectorAll("section").forEach(section => {
  const photo = section.dataset.photo, mine = marks[photo] || (marks[photo] = { choice: "", note: "" });
  section.querySelectorAll("input[type=radio]").forEach(radio => { radio.checked = radio.value === mine.choice; radio.onchange = () => { mine.choice = radio.value; localStorage.setItem(KEY, JSON.stringify(marks)); count(); }; });
  const note = section.querySelector("input[type=text]"); note.value = mine.note; note.oninput = () => { mine.note = note.value; localStorage.setItem(KEY, JSON.stringify(marks)); };
});
count();
document.getElementById("reveal").onclick = () => document.body.classList.toggle("revealed");
document.getElementById("save").onclick = () => {
  const rows = Object.keys(sides).map(photo => { const m = marks[photo] || {}, s = sides[photo];
    const better = m.choice === "A" ? s.A : m.choice === "B" ? s.B : m.choice; return { photo, A: s.A, B: s.B, marked: m.choice || "", better: better || "", note: m.note || "" }; });
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify({ made: "__MADE__", test_copy_settings: "__QUERY__", rows }, null, 2)], { type: "application/json" })); a.download = "marks.json"; a.click();
};
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the page for marking the live app against the test copy")
    parser.add_argument("--photos", type=Path, required=True, help="a folder of photos (jpg, jpeg, png, webp)")
    parser.add_argument("--other", type=Path, required=True, help="the other copy of the app: a folder like site/, with its models/ and ort/")
    parser.add_argument("--query", default="", help="settings for the other copy, as in its address, if it reads any")
    parser.add_argument("--wait", type=int, default=240, help="seconds to wait for one photo")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    APPS["test"] = (args.other.resolve(), 8015)
    photos = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not photos:
        raise SystemExit(f"no photos in {args.photos}")
    print(f"{len(photos)} photos; the test copy is run with: {args.query}")
    got = {"live": reports("live", photos, "", args.wait), "test": reports("test", photos, args.query, args.wait)}
    # Which app is "A" for each photo: half of the photos each way, in an order fixed by the photos' names,
    # so a page built again from the same photos keeps the same sides.
    order = [("live", "test"), ("test", "live")] * ((len(photos) + 1) // 2)
    random.Random("|".join(p.name for p in photos)).shuffle(order)
    sections, sides = [], {}
    for n, photo in enumerate(photos, start=1):
        a, b = order[n - 1]
        sides[photo.name] = {"A": a, "B": b}
        choices = "".join(f'<label><input type="radio" name="p{n}" value="{value}"> {text}</label>' for value, text in (("A", "A is better"), ("B", "B is better"), ("same", "About the same"), ("both bad", "Both are bad")))
        sections.append(
            f'<section data-photo="{html.escape(photo.name)}"><h2>Photo {n} of {len(photos)}</h2><img class="photo" src="{small(photo)}" alt="">'
            f'<div class="sides"><div class="side"><h3>A<span class="who">{a} app</span></h3>{side(got[a][photo.name])}</div>'
            f'<div class="side"><h3>B<span class="who">{b} app</span></h3>{side(got[b][photo.name])}</div></div>'
            f'<div class="mark">{choices}<input type="text" placeholder="A note, if you like (what was wrong, what you liked)"></div></section>')
    made = time.strftime("%Y-%m-%d %H:%M")
    page = (PAGE.replace("__COUNT__", str(len(photos))).replace("__SECTIONS__", "\n".join(sections)).replace("__SIDES__", json.dumps(sides))
            .replace("__KEY__", f"hidden-stickers-marks-{made}").replace("__MADE__", made).replace("__QUERY__", args.query))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(page)
    (args.out / "sides.json").write_text(json.dumps({"made": made, "test_copy_settings": args.query, "sides": sides}, indent=2))
    print(f"page: {args.out / 'index.html'}  ({(args.out / 'index.html').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
