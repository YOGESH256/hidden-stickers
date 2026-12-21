"""The live app and the test copy of it, timed step by step in a real browser on the same 20 test photos.

    PYTHONPATH=. python scripts/diagnostics/dfine_app.py                      # once: puts the test copy's model files in place
    PYTHONPATH=. python scripts/diagnostics/dfine_browser/app_time.py

Each app is served unchanged, with one added script that feeds it the photos and reads its own clock.
"""
import statistics
import sys
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402
from cutout import data  # noqa: E402

TEST = data.ROOT / "site_dfine"
RUNS = (
    ("live app: our finder, five looks", check.SITE, "", "site"),
    ("test copy: D-FINE nano, faces from our finder (one look)", TEST, "faces=ours", "site_ours"),
    ("test copy: D-FINE nano, faces from YuNet", TEST, "faces=yunet", "site_yunet"),
    ("test copy: D-FINE nano, no faces", TEST, "faces=none", "site_none"),
)


def main() -> None:
    print(f"{len(check.FILES)} test photos, headless Chrome, WASM. Times are the app's own clock, in ms per photo (middle of the 20).")
    print(f"{'':<58}{'find':>7}{'cut':>7}{'judge':>7}{'finish':>8}{'save':>7}{'whole run':>11}{'things found':>14}{'stickers':>10}{'threads':>9}")
    for name, folder, query, report_name in RUNS:
        handler = type("Handler", (check.Handler,), {"app": folder, "reports": (report_name,)})
        server = ThreadingHTTPServer(("127.0.0.1", check.PORT), partial(handler, directory=str(folder)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        report = check.browse(f"http://127.0.0.1:{check.PORT}/site/?as={report_name}" + ("&" + query if query else ""), check.OUT / f"browser_report_{report_name}.json", 900)
        server.shutdown()
        server.server_close()
        if report.get("error"):
            raise SystemExit(f"{name}: the page reported an error: {report['error']}\n{report.get('stack')}")
        photos = report["photos"]
        mid = lambda key: statistics.median(p["times"].get(key, 0) for p in photos)
        print(f"{name:<58}{mid('find'):>7.0f}{mid('cut'):>7.0f}{mid('judge'):>7.0f}{mid('finish'):>8.0f}{mid('save'):>7.0f}{statistics.median(p['seconds'] * 1000 for p in photos):>11.0f}"
              f"{statistics.mean(p['found'] for p in photos):>14.1f}{statistics.mean(p['stickers'] for p in photos):>10.1f}{report['threads']:>9}", flush=True)


if __name__ == "__main__":
    main()
