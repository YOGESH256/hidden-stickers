"""The web page: drop a photo in, download the stickers.

    python -m web.app          then open http://localhost:8000

The models are loaded once when this starts (about 20 seconds), then every
photo takes roughly 10 to 30 seconds. Everything runs on this Mac: the page
is only reachable from this computer and no photo leaves it.
"""

import base64
import io
import json
import secrets
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps, UnidentifiedImageError

from pipeline.run import KEEP_SCORE, LONGEST, Models, load_models, make_stickers, slug
from sticker.make import to_webp

PORT = 8000
MAX_UPLOAD = 30_000_000  # bytes

PAGE = Path(__file__).with_name("page.html")  # the page itself: layout, style and browser code

MODELS: Models | None = None
ONE_AT_A_TIME = threading.Lock()  # the models handle one photo at a time
ZIPS: dict[str, bytes] = {}  # the last few results, for "Download all"


TRACER = None  # SAM, loaded the first time the page asks for it
CAPTIONER = None  # SmolVLM, loaded the first time captions are asked for


def captioner():
    global CAPTIONER
    if CAPTIONER is None:
        from caption.write import Captioner

        assert MODELS is not None
        CAPTIONER = Captioner(MODELS.dev)
    return CAPTIONER


def sam_tracer():
    global TRACER
    if TRACER is None:
        from shape.trace import Tracer

        assert MODELS is not None
        TRACER = Tracer(MODELS.dev)
    return TRACER


def run(photo_bytes: bytes, captions: bool, keep_all: bool, use_sam: bool = False) -> dict:
    assert MODELS is not None
    with Image.open(io.BytesIO(photo_bytes)) as opened:
        # Upright and shrunk here, the same way the chain does it, so the
        # boxes sent back to the page line up with the photo it shows.
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    photo.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
    started = time.perf_counter()
    notes: list[str] = []
    with ONE_AT_A_TIME:
        MODELS.captioner = captioner() if captions else None
        # With no tracer the chain cuts every box with our own model (the default).
        MODELS.tracer = sam_tracer() if use_sam else None
        try:
            # Rejected stickers are only finished (captions take time) when the
            # page asked to see them; it then shows them greyed out.
            stickers = make_stickers(photo, MODELS, keep_all=keep_all, say=notes.append)
        finally:
            MODELS.captioner, MODELS.tracer = None, None
    found = int(notes[0].split()[1]) if notes and notes[0].startswith("found") else len(stickers)

    out, archive = [], io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        for n, candidate in enumerate(stickers, start=1):
            kept = candidate.score < 0 or candidate.score >= KEEP_SCORE
            if not kept and not keep_all:
                continue
            webp = to_webp(candidate.sticker)
            name = f"sticker_{n}_{slug(candidate.caption or candidate.label)}.webp"
            if kept:
                bundle.writestr(name, webp)
            out.append(
                {
                    "name": name,
                    "label": candidate.label,
                    "box": candidate.box,
                    "caption": candidate.caption,
                    "emoji": candidate.emoji,
                    "score": round(candidate.score, 3),
                    "kept": kept,
                    "kb": round(len(webp) / 1000),
                    "data": base64.b64encode(webp).decode(),
                }
            )
    token = secrets.token_urlsafe(8)
    ZIPS[token] = archive.getvalue()
    while len(ZIPS) > 5:
        ZIPS.pop(next(iter(ZIPS)))
    return {
        "id": token,
        "found": found,
        "seconds": round(time.perf_counter() - started, 1),
        "width": photo.width,
        "height": photo.height,
        "stickers": out,
    }


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str, code: int = 200, name: str = "") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def problem(self, text: str, code: int = 400) -> None:
        self.reply(json.dumps({"error": text}).encode(), "application/json", code)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path.startswith("/zip/") and path[5:] in ZIPS:
            self.reply(ZIPS[path[5:]], "application/zip", name="stickers.zip")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path != "/make":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD:
            self.problem(f"The photo must be under {MAX_UPLOAD // 1_000_000} MB.", 413)
            return
        options = parse_qs(url.query)
        try:
            result = run(
                self.rfile.read(length),
                captions=options.get("captions", ["0"])[0] == "1",
                keep_all=options.get("all", ["0"])[0] == "1",
                use_sam=options.get("cutter", ["ours"])[0] == "sam",
            )
        except (UnidentifiedImageError, OSError):
            self.problem("That file could not be opened as a photo. Use JPG, PNG or WebP (iPhone HEIC is not supported).")
            return
        self.reply(json.dumps(result).encode(), "application/json")

    def log_message(self, format: str, *args) -> None:  # keep the terminal quiet
        pass


def main() -> None:
    global MODELS
    print("loading models...")
    started = time.perf_counter()
    MODELS = load_models()
    print(f"ready in {time.perf_counter() - started:.0f}s  (judge: {'yes' if MODELS.judge else 'not trained yet'})")
    print(f"open http://localhost:{PORT}  (Ctrl+C here to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
