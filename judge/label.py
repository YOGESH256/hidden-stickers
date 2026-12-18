"""A small web page for marking sticker candidates good or bad.

    python -m judge.label          then open http://localhost:8001

Shows one candidate at a time: the part of the photo it came from, and the
sticker made from it. Press G for good, B for bad, U to undo the last one.
Answers are saved straight away in data/judge/labels.csv, so you can stop at
any time and carry on later.

"Good" means: you would be happy to send this sticker. Mark it bad when the
cut-out is wrong (bits missing, background left in), or the thing itself is
dull (a wall, half a chair).
"""

import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .collect import FOLDER, ITEMS, LIST, MORE

LABELS = FOLDER / "labels.csv"  # id, good (1 or 0)
PORT = 8001

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Label stickers</title>
<style>
  body { font: 16px -apple-system, sans-serif; margin: 0; background: #f4f4f5; color: #18181b; text-align: center; }
  h1 { font-size: 20px; margin: 18px 0 4px; }
  p { margin: 4px 0; color: #52525b; }
  .pair { display: flex; gap: 24px; justify-content: center; align-items: center; margin: 18px 0; flex-wrap: wrap; }
  .pair div { font-size: 13px; color: #71717a; }
  .pair img { display: block; width: 420px; height: 420px; object-fit: contain; border-radius: 12px; margin-bottom: 6px; background: #fff; }
  #sticker { background: repeating-conic-gradient(#d4d4d8 0% 25%, #fafafa 0% 50%) 0 0 / 28px 28px; }
  button { font: 600 18px -apple-system, sans-serif; padding: 14px 34px; margin: 0 8px; border: 0; border-radius: 10px; cursor: pointer; color: #fff; }
  #good { background: #16a34a; } #bad { background: #dc2626; } #undo { background: #71717a; }
  #count { font-variant-numeric: tabular-nums; margin-top: 14px; }
  kbd { background: rgba(255,255,255,.25); border-radius: 4px; padding: 1px 6px; margin-left: 6px; }
</style></head><body>
<h1>Would you send this sticker?</h1>
<p>Good: clean cut-out of something worth sending. Bad: messy cut-out, or a dull thing.</p>
<div class="pair">
  <div><img id="crop" alt="part of the photo"><span id="name"></span></div>
  <div><img id="sticker" alt="sticker">the sticker</div>
</div>
<button id="good">Good<kbd>G</kbd></button>
<button id="bad">Bad<kbd>B</kbd></button>
<button id="undo">Undo<kbd>U</kbd></button>
<p id="count"></p>
<script>
let current = null;
async function show(state) {
  current = state.id;
  document.getElementById('count').textContent =
    state.good + ' good, ' + state.bad + ' bad, ' + state.left + ' left to do';
  const done = !current;
  document.querySelector('.pair').style.visibility = done ? 'hidden' : 'visible';
  document.querySelector('h1').textContent = done ? 'All done for now. Thank you!' : 'Would you send this sticker?';
  if (done) return;
  document.getElementById('crop').src = '/img/' + current + '.jpg';
  document.getElementById('sticker').src = '/img/' + current + '.webp';
  document.getElementById('name').textContent = 'found as: ' + state.label;
}
async function send(path, body) {
  const reply = await fetch(path, {method: 'POST', body: JSON.stringify(body || {})});
  show(await reply.json());
}
const answer = good => current && send('/label', {id: current, good});
document.getElementById('good').onclick = () => answer(1);
document.getElementById('bad').onclick = () => answer(0);
document.getElementById('undo').onclick = () => send('/undo');
document.onkeydown = e => {
  const key = e.key.toLowerCase();
  if (key === 'g') answer(1); else if (key === 'b') answer(0); else if (key === 'u') send('/undo');
};
fetch('/state').then(r => r.json()).then(show);
</script></body></html>
"""


def read_labels() -> list[tuple[str, int]]:
    if not LABELS.exists():
        return []
    with LABELS.open() as f:
        return [(row["id"], int(row["good"])) for row in csv.DictReader(f)]


def write_labels(labels: list[tuple[str, int]]) -> None:
    with LABELS.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "good"])
        writer.writerows(labels)


def state() -> dict:
    """The next candidate without an answer, and the running totals."""
    labels = read_labels()
    answered = {name for name, _ in labels}
    with LIST.open() as f:
        waiting = [row for row in csv.DictReader(f) if row["id"] and row["id"] not in answered]
    if MORE.exists():
        # Candidates from generous finding are the ones the judge needs most: show them first.
        with MORE.open() as f:
            newer = {row["id"] for row in csv.DictReader(f)}
        waiting.sort(key=lambda row: row["id"] not in newer)
    good = sum(value for _, value in labels)
    first = waiting[0] if waiting else {"id": None, "label": ""}
    return {"id": first["id"], "label": first["label"], "good": good, "bad": len(labels) - good, "left": len(waiting)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/state":
            self.reply(json.dumps(state()).encode(), "application/json")
        elif self.path.startswith("/img/"):
            # Only plain file names from the items folder are served.
            name = self.path[len("/img/") :]
            file = ITEMS / name
            if "/" in name or ".." in name or not file.is_file():
                self.send_error(404)
                return
            self.reply(file.read_bytes(), "image/webp" if name.endswith(".webp") else "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        labels = read_labels()
        if self.path == "/label":
            labels = [pair for pair in labels if pair[0] != body["id"]] + [(str(body["id"]), 1 if body["good"] else 0)]
        elif self.path == "/undo":
            labels = labels[:-1]
        else:
            self.send_error(404)
            return
        write_labels(labels)
        self.reply(json.dumps(state()).encode(), "application/json")

    def log_message(self, format: str, *args) -> None:  # keep the terminal quiet
        pass


def main() -> None:
    if not LIST.exists():
        raise SystemExit("no candidates yet: run  python -m judge.collect  first")
    print(f"open http://localhost:{PORT}  (Ctrl+C here to stop; answers are already saved)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
