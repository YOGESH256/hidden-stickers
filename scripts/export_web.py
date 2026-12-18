"""Convert our trained models to the form a web browser can run (ONNX).

    uv sync --extra web
    uv run python scripts/export_web.py

PyTorch models only run in Python. ONNX is a plain file format for the same
layers and numbers that other programs can run, including a browser.

Written into site/models/:

    finder.onnx   our finder (finder/own.py): photo in, grid of answers out
    cutter.onnx   our box-aware cut-out model, with a second output: the
                  1,984 numbers the judge reads (judge/own.py)
    judge.json    the judge's own numbers: one weight per feature
    kinds.json    the finder's 80 names, in order

Every number in the two .onnx files is stored in 16 bits instead of 32,
which halves them to about 16 MB each. Cloudflare Pages accepts files up to
25 MB. This script checks what that costs by running the same pictures
through PyTorch and through the 16-bit files, and prints both results.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cutout import boxed  # noqa: E402
from cutout.predict import load_model  # noqa: E402
from cutout.train_boxed import to_input  # noqa: E402
from finder import own as finder  # noqa: E402
from judge import own as judge_own  # noqa: E402
from judge.collect import ITEMS  # noqa: E402
from judge.label import read_labels  # noqa: E402
from judge.model import Judge  # noqa: E402

OUT = ROOT / "site" / "models"
CUTTER = ROOT / "runs" / "boxed_128" / "best.pt"
FINDER = ROOT / "runs" / "finder_224_faces" / "best.pt"  # round 3: also finds faces
CPU = torch.device("cpu")


def export(model: torch.nn.Module, example: torch.Tensor, name: str, outputs: list[str], any_size: bool) -> Path:
    """Write site/models/<name>.onnx with 16-bit numbers."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.onnx"
    # any_size: the picture's height and width are left open, so one file
    # serves 128-pixel cut-outs and 256-pixel judging.
    axes = {"picture": {0: "count", 2: "height", 3: "width"}} if any_size else {"picture": {0: "count"}}
    torch.onnx.export(model.cpu().eval(), (example,), str(path), input_names=["picture"], output_names=outputs, dynamic_axes=axes, opset_version=17, dynamo=False)
    # keep_io_types: the browser still hands over and gets back ordinary 32-bit
    # numbers; only the model's own stored numbers are 16-bit.
    onnx.save(convert_float_to_float16(onnx.load(str(path)), keep_io_types=True), str(path))
    print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")
    return path


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # one thread, like the plainest browser setup
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main() -> None:
    print("finder:")
    find_model = finder.load(FINDER, CPU)
    find_path = export(find_model, torch.zeros(1, 3, finder.SIZE, finder.SIZE), "finder", ["answer"], any_size=False)
    pictures = torch.randn(4, 3, finder.SIZE, finder.SIZE)
    photos = np.load(ROOT / "data" / "cache" / "finder_exam_256_photos.npy", mmap_mode="r")[:40]
    pictures = torch.nn.functional.interpolate(
        ((torch.from_numpy(np.ascontiguousarray(photos)).permute(0, 3, 1, 2).float() / 255) - 0.5) / 0.25, size=(finder.SIZE, finder.SIZE), mode="bilinear", align_corners=False
    )
    with torch.no_grad():
        ours = find_model(pictures)
    run = session(find_path)
    started = time.perf_counter()
    theirs = torch.from_numpy(np.concatenate([run.run(["answer"], {"picture": pictures[n : n + 1].numpy()})[0] for n in range(len(pictures))]))
    per = (time.perf_counter() - started) / len(pictures)
    same = sum(
        [(round(b["box"][0], 2), round(b["box"][1], 2), b["kind"]) for b in x] == [(round(b["box"][0], 2), round(b["box"][1], 2), b["kind"]) for b in y]
        for x, y in zip(finder.read_boxes(ours), finder.read_boxes(theirs))
    )
    print(f"  same boxes as PyTorch on {same} of {len(pictures)} photos; {per:.2f} s per photo on one processor thread")

    print("cut-out model, with the judge's eyes:")
    net, size = load_model(CUTTER, CPU)
    eyes = judge_own.CutterWithEyes(net).eval()
    cut_path = export(eyes, torch.zeros(1, 4, size, size), "cutter", ["answer", "features"], any_size=True)
    run = session(cut_path)
    exam_photos, exam_boxes, strength = boxed.load("exam")
    x = to_input(np.asarray(exam_photos[:300]), np.asarray(exam_boxes[:300]), CPU)
    truth = np.asarray(strength[:300]) > 127
    with torch.no_grad():
        ours = eyes(x)[0].numpy()
    started = time.perf_counter()
    theirs = np.concatenate([run.run(["answer"], {"picture": x[n : n + 1].numpy()})[0] for n in range(len(x))])
    per = (time.perf_counter() - started) / len(x)

    def iou(scores: np.ndarray) -> float:
        guess = scores[:, 0] > 0
        return float(((guess & truth).sum(axis=(1, 2)) / (guess | truth).sum(axis=(1, 2)).clip(min=1)).mean())

    print(f"  cut-out exam on 300 boxed things: PyTorch {iou(ours):.4f}, browser file {iou(theirs):.4f}; {per:.2f} s per cut-out on one thread")

    print("judge:")
    saved = Judge.load(judge_own.OUT)
    labels = read_labels()[:60]
    stickers = [Image.open(ITEMS / f"{name}.webp").convert("RGBA") for name, _ in labels]
    x = judge_own.sticker_input(stickers)
    with torch.no_grad():
        ours = saved.score_features(eyes(x)[1].numpy())
    started = time.perf_counter()
    feats = np.concatenate([run.run(["features"], {"picture": x[n : n + 1].numpy()})[0] for n in range(len(x))])
    per = (time.perf_counter() - started) / len(x)
    theirs = saved.score_features(feats)
    flipped = int(((ours >= 0.5) != (theirs >= 0.5)).sum())
    print(f"  on {len(x)} stickers: biggest score difference from PyTorch {np.abs(ours - theirs).max():.3f}, keep/drop answers changed: {flipped}; {per:.2f} s per sticker on one thread")
    numbers = {
        "size": judge_own.SIZE,
        "mean": [round(float(v), 5) for v in saved.mean],
        "spread": [round(float(v), 5) for v in saved.spread],
        "weights": [round(float(v), 6) for v in saved.weights],
        "offset": round(float(saved.offset), 6),
    }
    (OUT / "judge.json").write_text(json.dumps(numbers))
    (OUT / "kinds.json").write_text(json.dumps(finder.KINDS[: finder.COCO]))
    print(f"  site/models/judge.json  {(OUT / 'judge.json').stat().st_size / 1e3:.0f} KB")
    for old in ("cutter.half.onnx", "finder.half.onnx"):
        (OUT / old).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
