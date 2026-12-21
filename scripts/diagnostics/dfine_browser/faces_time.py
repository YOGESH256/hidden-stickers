"""Time the two ways of finding faces in a real browser (the 20 test photos, WASM, up to 4 threads).

    PYTHONPATH=. python scripts/diagnostics/dfine_browser/faces_time.py
"""
import sys
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402


class Handler(check.Handler):
    pages = {"/": "faces.html", "/faces.js": "faces.js"}
    reports = ("faces",)

    def do_GET(self) -> None:
        if self.path == "/models/face/face_detection_yunet_2023mar.onnx":
            self.send_file(check.OUT / "face" / "face_detection_yunet_2023mar.onnx", "application/octet-stream")
        else:
            super().do_GET()


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", check.PORT), partial(Handler, directory=str(check.SITE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    report = check.browse(f"http://127.0.0.1:{check.PORT}/", check.OUT / "browser_report_faces.json", 600)
    server.shutdown()
    if report.get("error"):
        raise SystemExit(f"the page reported an error: {report['error']}\\n{report.get('stack')}")
    print(f"browser: {report['agent'].split(') ')[-1]}, headless | WASM, {report['threads']} threads | {len(check.FILES)} test photos, shrinking the photo included")
    for name, entry in report["ways"].items():
        print(f"  {name:<34} file {entry['megabytes']:>6.2f} MB | starts in {entry['startMs']:>4.0f} ms | per photo: {check.middle(entry['ms'])}")


if __name__ == "__main__":
    main()
