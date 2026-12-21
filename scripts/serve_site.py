"""Serve the browser version (site/) on this computer, for trying it before it is deployed.

    uv run python scripts/serve_site.py            # then open http://localhost:8010
    uv run python scripts/serve_site.py --site site_dfine --port 8012     # a test copy of the app
    uv run python scripts/serve_site.py --site site_dfine --port 8012 --lan   # ... reachable from a phone on the same Wi-Fi

It sends the same two headers as site/_headers does on Cloudflare, which let
the browser use several processor cores.

For automatic tests:  --test-dir DIR  serves DIR/photos/ at /photos/, opens
/?test=<photo name> with a small extra script that runs that photo through
the page, and saves what the page reports as DIR/report_<photo name>.json,
plus the finished page itself as DIR/snapshot_<photo name>.html.
"""

import argparse
import json
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SITE = Path(__file__).resolve().parents[1] / "site"

TEST_SCRIPT = """<script>
(async () => {
  const name = new URLSearchParams(location.search).get('test');
  const send = body => fetch('/report?name=' + encodeURIComponent(name), {method: 'POST', body: JSON.stringify(body)});
  const asDataUrl = blob => new Promise(done => { const r = new FileReader(); r.onload = () => done(r.result); r.readAsDataURL(blob); });
  try {
    const blob = await (await fetch('/photos/' + name)).blob();
    const result = await HiddenStickers.make(new File([blob], name));
    const stickers = [];
    for (const s of result.stickers) stickers.push({label: s.label, box: s.box, score: s.score, gold: s.gold, name: s.name, type: s.blob.type, size: s.blob.size, data: await asDataUrl(s.blob)});
    await send({found: result.found, repeats: result.repeats, width: result.width, height: result.height, seconds: result.seconds, times: result.times,
                threads: ort.env.wasm.numThreads, isolated: self.crossOriginIsolated, stickers});
    // The finished page as one file, to look at afterwards.
    document.querySelectorAll('#grid img').forEach((img, n) => { img.src = stickers[n].data; });
    const html = '<!doctype html>' + document.documentElement.outerHTML.replace(/<script[^]*?<.script>/g, '')
      .replace('<head>', '<head><base href="' + location.origin + '/">');
    await fetch('/snapshot?name=' + encodeURIComponent(name), {method: 'POST', body: html});
  } catch (problem) { await send({error: String(problem), stack: problem && problem.stack}); }
})();
</script>"""


class Handler(SimpleHTTPRequestHandler):
    test_dir: Path | None = None
    site: Path = SITE
    keep: bool = False  # let the browser keep model and runtime files, as site/_headers does on Cloudflare
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream"}

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        kept = self.keep and urlparse(self.path).path.startswith(("/models/", "/ort/"))
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if kept else "no-store")
        super().end_headers()

    def send_bytes(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if self.test_dir and url.path == "/" and "test" in parse_qs(url.query):
            page = (self.site / "index.html").read_text().replace("</body>", TEST_SCRIPT + "</body>")
            self.send_bytes(page.encode(), "text/html; charset=utf-8")
        elif self.test_dir and url.path.startswith("/photos/"):
            name = url.path[len("/photos/") :]
            file = self.test_dir / "photos" / name
            if "/" in name or ".." in name or not file.is_file():  # only plain file names from the photos folder
                self.send_error(404)
                return
            self.send_bytes(file.read_bytes(), "image/jpeg")
        else:
            super().do_GET()

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if not self.test_dir or url.path not in ("/report", "/snapshot"):
            self.send_error(404)
            return
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", parse_qs(url.query).get("name", ["photo"])[0])
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if url.path == "/snapshot":
            (self.test_dir / f"snapshot_{name}.html").write_bytes(body)
        else:
            json.loads(body)  # refuse anything that is not JSON
            (self.test_dir / f"report_{name}.json").write_bytes(body)
        self.send_bytes(b"{}", "application/json")

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve site/ locally")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--test-dir", type=Path, default=None)
    parser.add_argument("--site", type=Path, default=SITE, help="the folder to serve (default site/; site_dfine/ is a test copy)")
    parser.add_argument("--keep", action="store_true", help="let the browser keep the model files between visits, as the real site does (default: fetch everything afresh, for development)")
    parser.add_argument("--lan", action="store_true", help="also answer other devices on this network, such as a phone (default: this computer only)")
    args = parser.parse_args()
    Handler.test_dir, Handler.site, Handler.keep = args.test_dir, args.site.resolve(), args.keep
    print(f"open http://localhost:{args.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port), partial(Handler, directory=str(Handler.site))).serve_forever()


if __name__ == "__main__":
    main()
