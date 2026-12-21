"""The app, timed step by step in a real browser on the 20 test photos.

    PYTHONPATH=. python scripts/diagnostics/dfine_browser/app_time.py
    PYTHONPATH=. python scripts/diagnostics/dfine_browser/app_time.py OTHER_FOLDER   # also a second copy of the app, to compare

The app is served unchanged, with one added script that feeds it the photos and reads its own clock.
In December 2026 this timed the app with our own finder (five looks: 592 ms to find, 1,211 ms a photo)
against a copy with D-FINE nano and YuNet (112 ms and 597 ms); that copy is now site/ itself.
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

RUNS = [("the app (site/)", check.SITE, "", "site")] + [(f"another copy ({Path(folder).name}/)", Path(folder).resolve(), "", "site_other") for folder in sys.argv[1:2]]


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
