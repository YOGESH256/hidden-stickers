"""Convert our trained models to the form a web browser can run (ONNX).

    uv sync --extra web
    uv run python scripts/export_web.py

PyTorch models only run in Python. ONNX is a plain file format for the same
layers and numbers that other programs can run, including a browser.

Each model is written twice into site/models/:

    <name>.onnx        every number stored in 32 bits (what we trained with)
    <name>.half.onnx   every number stored in 16 bits: half the file size

Cloudflare Pages accepts files up to 25 MB, and our models are 31 MB at 32
bits, so the web page uses the 16-bit files. This script also checks what
that costs: it runs the cut-out exam with PyTorch, with the 32-bit file and
with the 16-bit file, and prints the three scores side by side.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cutout import boxed, data  # noqa: E402
from cutout.predict import load_model  # noqa: E402
from cutout.train_boxed import to_input  # noqa: E402

OUT = ROOT / "site" / "models"
CUTTER = ROOT / "runs" / "boxed_128" / "best.pt"
FINDER = ROOT / "runs" / "finder_224" / "best.pt"


def export(model: torch.nn.Module, example: torch.Tensor, name: str) -> tuple[Path, Path]:
    """Write <name>.onnx and <name>.half.onnx; return both paths."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    OUT.mkdir(parents=True, exist_ok=True)
    full, half = OUT / f"{name}.onnx", OUT / f"{name}.half.onnx"
    torch.onnx.export(model.cpu().eval(), (example,), str(full), input_names=["picture"], output_names=["answer"], opset_version=17, dynamo=False)
    # keep_io_types: the browser still hands over and gets back ordinary 32-bit
    # numbers; only the model's own stored numbers and inner sums are 16-bit.
    onnx.save(convert_float_to_float16(onnx.load(str(full)), keep_io_types=True), str(half))
    for path in (full, half):
        print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")
    return full, half


def run(path: Path, pictures: np.ndarray) -> np.ndarray:
    """A model file's answers for a stack of pictures, one at a time (as the browser will)."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([session.run(None, {"picture": pictures[n : n + 1]})[0] for n in range(len(pictures))])


def mean_iou(scores: np.ndarray, truth: np.ndarray) -> float:
    guess = scores[:, 0] > 0
    hits = (guess & truth).sum(axis=(1, 2))
    union = (guess | truth).sum(axis=(1, 2)).clip(min=1)
    return float((hits / union).mean())


def main() -> None:
    print("cut-out model (box-aware):")
    model, size = load_model(CUTTER, torch.device("cpu"))
    full, half = export(model, torch.zeros(1, 4, size, size), "cutter")

    photos, boxes, strength = boxed.load("exam")
    pictures = to_input(np.asarray(photos), np.asarray(boxes), torch.device("cpu")).numpy()
    truth = np.asarray(strength) > 127
    with torch.no_grad():
        torch_scores = np.concatenate([model(torch.from_numpy(pictures[s : s + 64])).numpy() for s in range(0, len(pictures), 64)])
    full_scores, half_scores = run(full, pictures), run(half, pictures)
    print(f"  exam on {len(pictures)} boxed things (1.0 is perfect):")
    print(f"    PyTorch, 32-bit     {mean_iou(torch_scores, truth):.4f}")
    print(f"    browser file 32-bit {mean_iou(full_scores, truth):.4f}   biggest difference from PyTorch in any number: {np.abs(full_scores - torch_scores).max():.5f}")
    print(f"    browser file 16-bit {mean_iou(half_scores, truth):.4f}   biggest difference from PyTorch in any number: {np.abs(half_scores - torch_scores).max():.5f}")
    changed = ((half_scores > 0) != (torch_scores > 0)).mean()
    print(f"    pixels whose keep/erase answer changed with 16-bit: {changed:.4%}")

    if FINDER.exists():
        from finder import own

        print("finder:")
        export(own.load(FINDER, torch.device("cpu")), torch.zeros(1, 3, own.SIZE, own.SIZE), "finder")
    else:
        print("finder: not trained yet, skipped")


if __name__ == "__main__":
    main()
