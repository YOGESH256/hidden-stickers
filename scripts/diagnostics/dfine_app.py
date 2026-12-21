"""Put the model files the test copy of the app (site_dfine/) needs into place. Nothing is downloaded.

    PYTHONPATH=. python scripts/diagnostics/export_dfine.py     # once: writes runs/dfine_test/dfine_n_640_32.onnx
    PYTHONPATH=. python scripts/diagnostics/dfine_app.py
    python scripts/serve_site.py --site site_dfine --port 8012   # then open http://localhost:8012

site_dfine/models and site_dfine/ort are not kept in git, like site/models and site/ort.
"""
import shutil

from cutout import data

SITE, TEST, MADE = data.ROOT / "site", data.ROOT / "site_dfine", data.ROOT / "runs" / "dfine_test"
WANTED = {
    "dfine_n_640_32.onnx": MADE / "dfine_n_640_32.onnx",  # the finder under test, 32-bit
    "cutter.onnx": SITE / "models" / "cutter.onnx",  # ours, as in the live app
    "judge.onnx": SITE / "models" / "judge.onnx",  # ours, as in the live app
    "finder.onnx": SITE / "models" / "finder.onnx",  # ours: in the test copy only for face boxes (?faces=ours)
    "kinds.json": SITE / "models" / "kinds.json",  # the 80 names: D-FINE nano's kinds are COCO's too, in the same order
    "yunet.onnx": MADE / "face" / "face_detection_yunet_2023mar.onnx",  # a ready-made face finder (?faces=yunet)
}


def main() -> None:
    (TEST / "models").mkdir(parents=True, exist_ok=True)
    for name, source in WANTED.items():
        if not source.exists():
            print(f"  missing: {source} (the test copy will fail where it needs {name})")
            continue
        shutil.copyfile(source, TEST / "models" / name)
        print(f"  models/{name:<22} {source.stat().st_size / 1e6:>6.2f} MB  from {source.relative_to(data.ROOT)}")
    if (TEST / "ort").exists():
        shutil.rmtree(TEST / "ort")
    shutil.copytree(SITE / "ort", TEST / "ort")
    print(f"  ort/  {sum(f.stat().st_size for f in (TEST / 'ort').iterdir()) / 1e6:.1f} MB  the same browser runtime as the live app")


if __name__ == "__main__":
    main()
