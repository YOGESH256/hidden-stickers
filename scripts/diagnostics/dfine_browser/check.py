"""D-FINE nano in a real browser: how fast is it, and does it give what PyTorch gives?

    PYTHONPATH=. python scripts/diagnostics/export_dfine.py                  # once: writes the ONNX files
    PYTHONPATH=. python scripts/diagnostics/dfine_browser/check.py
    PYTHONPATH=. python scripts/diagnostics/dfine_browser/check.py --reuse   # compare again without opening the browser

What it does:

1. Shrinks the 20 test photos to 640 x 640 in Python and saves the pixels, so that
   PyTorch and the browser can be given exactly the same numbers.
2. Serves a test page (index.html, test.js) with the same two headers the app is
   served with, and opens it in headless Chrome. The page runs the ONNX file with
   ONNX Runtime Web (WASM, up to 4 threads, as site/app.js sets it) and reports back.
3. Opens the app itself, unchanged, on the same 20 photos, for our own finder's time.
4. Runs PyTorch on the saved pixels and compares guess by guess.

Nothing in site/ is changed. Reports are written to runs/dfine_test/.
"""
import json
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image
from transformers import DFineForObjectDetection

from cutout import boxed, data
from finder.train_own import listing, overlap

HERE = Path(__file__).resolve().parent
SITE = data.ROOT / "site"
OUT = data.ROOT / "runs" / "dfine_test"
PORT = 8011
SIDE = 640
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAME = "ustc-community/dfine-nano-coco"

listed = listing()["exam"]
PICKS = sorted(np.random.default_rng(0).choice(len(listed), 20, replace=False).tolist())  # the same 20 as side_by_side.py
FILES = [listed[n]["file"] for n in PICKS]


def shrunk(file: str) -> np.ndarray:
    with Image.open(boxed.COCO / "val2017" / file) as opened:
        return np.asarray(opened.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream"}
    files = FILES  # the photos this server hands out (recall.py serves all 500)
    pages = {"/": "index.html", "/test.js": "test.js"}  # address -> file next to this script
    reports = ("dfine", "site")  # the reports a page may send
    app = SITE  # the app served at /site/ with the timing script added (app_time.py also serves the test copy)

    def log_message(self, *args) -> None:
        pass

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_bytes(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, kind: str) -> None:
        if path.is_file():
            self.send_bytes(path.read_bytes(), kind)
        else:
            self.send_error(404)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        plain = re.fullmatch(r"[A-Za-z0-9_.-]+", path.rsplit("/", 1)[-1]) is not None and ".." not in path
        if path in self.pages:
            self.send_file(HERE / self.pages[path], "text/javascript" if path.endswith(".js") else "text/html; charset=utf-8")
        elif path == "/list.json":
            self.send_bytes(json.dumps(self.files).encode(), "application/json")
        elif path.startswith("/photos/") and plain and path[8:] in self.files:
            self.send_file(boxed.COCO / "val2017" / path[8:], "image/jpeg")
        elif path.startswith("/inputs/") and plain:
            self.send_file(OUT / "browser_inputs" / path[8:], "application/octet-stream")
        elif path.startswith("/models/") and plain:
            self.send_file(OUT / path[8:], "application/octet-stream")
        elif path.startswith("/ort/") and plain:
            self.send_file(SITE / "ort" / path[5:], self.guess_type(path))
        elif path == "/site/":
            # The app's own page, unchanged, plus one script that runs the test photos through it.
            page = (self.app / "index.html").read_text().replace("</body>", "<script>" + (HERE / "site_timing.js").read_text() + "</script></body>")
            self.send_bytes(page.encode(), "text/html; charset=utf-8")
        elif path.startswith("/site/") and ".." not in path:
            self.send_file(self.app / path[6:], self.guess_type(path))
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        name = parse_qs(url.query).get("name", [""])[0]
        if url.path != "/report" or name not in self.reports:
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        json.loads(body)
        (OUT / f"browser_report_{name}.json").write_bytes(body)
        self.send_bytes(b"{}", "application/json")


def browse(address: str, report: Path, wait: int) -> dict:
    """Open the address in headless Chrome and wait for the page to send its report."""
    report.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:  # the browser may still be tidying its own files
        chrome = subprocess.Popen([CHROME, "--headless=new", "--no-first-run", f"--user-data-dir={profile}", "--window-size=1280,1000", address], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started = time.time()
        while time.time() - started < wait and not report.exists():
            time.sleep(1)
        time.sleep(1)
        chrome.terminate()
        chrome.wait()
    if not report.exists():
        raise SystemExit(f"no report from {address} after {wait} s")
    return json.loads(report.read_text())


def middle(values) -> str:
    values = sorted(values)
    return f"middle {statistics.median(values):.0f} ms, average {statistics.mean(values):.0f} ms, fastest {values[0]:.0f}, slowest {values[-1]:.0f}"


def corners(g) -> tuple:
    return (g[2] - g[4] / 2, g[3] - g[5] / 2, g[2] + g[4] / 2, g[3] + g[5] / 2)


def compare(ours: list[list], theirs: list[list], mark: float = 0.3) -> dict:
    """PyTorch's guesses against the browser's, for one photo. A guess is [sureness, kind, cx, cy, w, h].

    Every PyTorch guess above the pass mark is paired with a browser guess of the same kind,
    the closest pairs first (crowded photos have several nearly equal guesses on one thing;
    pairing by overlap alone would mix them up).
    """
    mine = [g for g in ours if g[0] > mark]
    out = {"torch": len(mine), "browser": sum(g[0] > mark for g in theirs), "paired": 0, "scores": [], "sides": []}
    pairs = []
    for i, g in enumerate(mine):
        for j, h in enumerate(theirs):
            if h[1] == g[1] and overlap(corners(g), corners(h)) >= 0.5:
                side = max(abs(a - b) for a, b in zip(corners(g), corners(h)))
                pairs.append((abs(h[0] - g[0]) + side, i, j, abs(h[0] - g[0]), side))
    used_i, used_j = set(), set()
    for _, i, j, score, side in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i), used_j.add(j)
            out["paired"] += 1
            out["scores"].append(score)
            out["sides"].append(side)
    return out


def main() -> None:
    inputs = OUT / "browser_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    pixels = [shrunk(file) for file in FILES]
    for n, small in enumerate(pixels):
        (inputs / f"{n}.bin").write_bytes(small.tobytes())
    for needed in ("dfine_n_640.onnx", "dfine_n_640_32.onnx"):
        if not (OUT / needed).exists():
            raise SystemExit(f"{needed} is not in {OUT}: run scripts/diagnostics/export_dfine.py first")

    version = subprocess.run([CHROME, "--version"], capture_output=True, text=True).stdout.strip()
    print(f"browser: {version}, headless | test page http://127.0.0.1:{PORT}/ | {len(FILES)} test photos", flush=True)
    if "--reuse" in sys.argv:  # only compare again, from the reports of the last run
        dfine, site = (json.loads((OUT / f"browser_report_{name}.json").read_text()) for name in ("dfine", "site"))
    else:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), partial(Handler, directory=str(SITE)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        dfine = browse(f"http://127.0.0.1:{PORT}/", OUT / "browser_report_dfine.json", 600)
        site = browse(f"http://127.0.0.1:{PORT}/site/", OUT / "browser_report_site.json", 600)
        server.shutdown()
    for name, report in (("test page", dfine), ("app page", site)):
        if report.get("error"):
            raise SystemExit(f"the {name} reported an error: {report['error']}\n{report.get('stack')}")

    print(f"\nTIME PER PHOTO IN THE BROWSER (WASM, {dfine['threads']} threads, cross-origin isolated: {dfine['isolated']}, {dfine['cores']} cores seen)")
    for name, entry in dfine["models"].items():
        runs = [p["runMs"] for p in entry["photos"]]
        whole = [p["shrinkMs"] + p["ownRunMs"] for p in entry["photos"]]
        print(f"  D-FINE nano, {name} ({entry['megabytes']:.1f} MB): starts in {entry['startMs']:.0f} ms, first run {entry['firstRunMs']:.0f} ms")
        print(f"      the model alone, one look at 640 px:       {middle(runs)}")
        print(f"      shrink the photo on a canvas + the model:  {middle(whole)}")
    finds = [p["times"]["find"] for p in site["photos"]]
    print(f"  OUR FINDER in the app as it is today ({site['threads']} threads), five looks at 224 px, shrinking included:")
    print(f"      finding, per photo:                        {middle(finds)}")
    print(f"      for scale, the app's whole run per photo:  {middle([p['seconds'] * 1000 for p in site['photos']])}")
    print(f"      steps of the app, average ms per photo: " + ", ".join(f"{key} {statistics.mean(p['times'].get(key, 0) for p in site['photos']):.0f}" for key in sorted({k for p in site['photos'] for k in p['times']})))

    print("\nSAME ANSWERS AS PYTORCH? (guesses above 0.3; a guess pairs with the browser's when they overlap by half or more)")
    model = DFineForObjectDetection.from_pretrained(NAME).eval()
    torch_guesses = []
    for small in pixels:
        x = torch.from_numpy(small.transpose(2, 0, 1)[None].copy()).float() / 255
        with torch.no_grad():
            out = model(pixel_values=x)
        sure, kind = out.logits[0].sigmoid().max(dim=-1)
        torch_guesses.append([[float(p), int(k), *[float(v) for v in box]] for p, k, box in zip(sure, kind, out.pred_boxes[0]) if p > 0.05])
    for name, entry in dfine["models"].items():
        for key, what in (("samePixels", "given the very same pixels as PyTorch"), ("ownPixels", "photo shrunk by the browser itself")):
            rows = [compare(ours, photo[key]) for ours, photo in zip(torch_guesses, entry["photos"])]
            scores, sides = np.array([s for r in rows for s in r["scores"]]), np.array([s for r in rows for s in r["sides"]])
            print(f"  {name}, {what}:")
            print(f"      PyTorch {sum(r['torch'] for r in rows)} guesses, browser {sum(r['browser'] for r in rows)}; paired with one of the same kind: {sum(r['paired'] for r in rows)}; "
                  f"photos where both give the same number of guesses: {sum(r['torch'] == r['browser'] == r['paired'] for r in rows)} of {len(rows)}")
            print(f"      difference in sureness: middle {np.median(scores):.4f}, 95 in 100 under {np.percentile(scores, 95):.4f}, largest {scores.max():.4f} | "
                  f"in a box side, as a share of the photo: middle {np.median(sides):.4f}, 95 in 100 under {np.percentile(sides, 95):.4f}, largest {sides.max():.4f}")
            if key == "samePixels":
                for file, r in zip(FILES, rows):
                    print(f"        {file}: PyTorch {r['torch']}, browser {r['browser']}, paired {r['paired']}, largest sureness difference {max(r['scores'], default=0):.4f}, box side {max(r['sides'], default=0):.4f}")

if __name__ == "__main__":
    main()
