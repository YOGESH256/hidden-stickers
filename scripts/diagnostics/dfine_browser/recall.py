"""D-FINE nano on the 500 exam photos, run in a real browser that shrinks each photo itself.

    PYTHONPATH=. python scripts/diagnostics/dfine_browser/recall.py
    PYTHONPATH=. python scripts/diagnostics/dfine_browser/recall.py --reuse   # mark again without opening the browser

The exam number we have (found 88%, 59% of boxes right at pass mark 0.3) came from
PyTorch, with each photo shrunk to 640 x 640 by Python. A browser shrinks a photo its
own way, and the finder's answers move with the pixels. This runs the 32-bit ONNX file
in headless Chrome on all 500 photos, shrunk in several ways, and marks each way exactly
as the Python number was marked, next to PyTorch on the same photos.
"""
import json
import sys
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image
from transformers import DFineForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402  (the server and the browser launcher)
from cutout import boxed, data  # noqa: E402
from finder.exam_own import tally  # noqa: E402
from finder.train_own import MIN_SHARE, MIN_SIDE, listing  # noqa: E402

OUT = check.OUT
listed = listing()["exam"]
FILES = [item["file"] for item in listed]
truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]] for item in listed]
big = lambda b: (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE
ROWS: dict[int, dict] = {}


class Handler(check.Handler):
    files = FILES
    pages = {"/": "recall.html", "/recall.js": "recall.js"}
    reports = ("recall",)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path == "/guesses":
            ROWS[int(parse_qs(url.query)["n"][0])] = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self.send_bytes(b"{}", "application/json")
        else:
            super().do_POST()


def mark(name: str, per_photo: list[list]) -> None:
    """per_photo: for each exam photo, its guesses [sureness, kind, cx, cy, w, h]."""
    scored = []
    for found in per_photo:
        boxes = [(g[0], (g[2] - g[4] / 2, g[3] - g[5] / 2, g[2] + g[4] / 2, g[3] + g[5] / 2)) for g in found]
        scored.append(sorted([g for g in boxes if big(g[1])], reverse=True))
    at = tally([[b for p, b in f if p > 0.3] for f in scored], truths)
    five = tally([[b for _, b in f[:5]] for f in scored], truths)
    sizes = ", ".join(f"{k.split(',')[0]} {v[0]:.1%}" for k, v in at["by size"].items())
    print(f"  {name:<36} pass mark 0.3: found {at['found']:.1%}, {at['right']:.1%} of boxes right, {at['per photo']:.1f} boxes a photo ({sizes}) | its 5 surest: found {five['found']:.1%}", flush=True)
    return at["found"]


def main() -> None:
    saved = OUT / "browser_recall.json"
    if "--reuse" in sys.argv:
        kept = json.loads(saved.read_text())
        report, rows = kept["report"], kept["rows"]
    else:
        server = ThreadingHTTPServer(("127.0.0.1", check.PORT), partial(Handler, directory=str(check.SITE)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        report = check.browse(f"http://127.0.0.1:{check.PORT}/", OUT / "browser_report_recall.json", 3600)
        server.shutdown()
        if report.get("error"):
            raise SystemExit(f"the page reported an error: {report['error']}\n{report.get('stack')}")
        rows = [ROWS[n] for n in range(len(FILES))]
        saved.write_text(json.dumps({"report": report, "rows": rows}))
    print(f"{len(FILES)} exam photos, {sum(len(t) for t in truths)} true things | browser: {report['agent'].split(') ')[-1]} | WASM, {report['threads']} threads | file dfine_n_640_32.onnx")

    model = DFineForObjectDetection.from_pretrained(check.NAME).eval()
    python = []
    for file in FILES:
        with Image.open(boxed.COCO / "val2017" / file) as opened:
            small = np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR))
        with torch.no_grad():
            out = model(pixel_values=torch.from_numpy(small.transpose(2, 0, 1)[None].copy()).float() / 255)
        sure, kind = out.logits[0].sigmoid().max(dim=-1)
        python.append([[float(p), int(k), *[float(v) for v in box]] for p, k, box in zip(sure, kind, out.pred_boxes[0]) if p > 0.05])
    print("\nPYTHON (PyTorch, photo shrunk by Python's picture library): the number we had")
    base = mark("PyTorch", python)
    print("\nBROWSER (ONNX Runtime Web), by the way the photo is shrunk to 640 x 640:")
    for way in report["ways"]:
        found = mark(way, [row["guesses"][way] for row in rows])
        print(f"      {(found - base) * 100:+.1f} points on found against Python | shrinking takes {report['ms'][way]:.1f} ms a photo")


if __name__ == "__main__":
    main()
