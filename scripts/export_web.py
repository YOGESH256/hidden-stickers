"""Convert our trained models to the form a web browser can run (ONNX).

    uv sync --extra web
    uv run python scripts/export_web.py                 # everything
    uv run python scripts/export_web.py finder          # only the finders (or: cutter, judge)

PyTorch models only run in Python. ONNX is a plain file format for the same
layers and numbers that other programs can run, including a browser.

Written into site/models/:

    dfine.onnx    the finder (finder/ready.py): D-FINE nano taught faces by us, photo in, 300 guesses out.
                  (Without the taught file: the makers' D-FINE nano, and yunet.onnx for faces.)
    cutter.onnx   our box-aware cut-out model: photo and box in, shape out
    judge.onnx    our small judge (judge/distil.py): sticker in, score out
    kinds.json    the names the finder answers with, in order: COCO's 80 kinds, then "face"

In our own two models every number is stored in 16 bits instead of 32, which
halves them (cutter about 16 MB, judge about 9 MB). D-FINE nano stays in 32
bits (15.5 MB): in 16 its answers shift a little, in 32 they are exactly
PyTorch's. Cloudflare Pages accepts files up to 25 MB. This script runs the
same pictures through PyTorch and through each file, and prints both results.
"""

import json
import shutil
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
from finder import ready  # noqa: E402
from judge import distil  # noqa: E402
from judge.collect import ITEMS  # noqa: E402
from judge.label import read_labels  # noqa: E402

OUT = ROOT / "site" / "models"
CUTTER = ROOT / "runs" / "boxed_128_wobble" / "best.pt"  # box-aware, used to our finder's loose boxes
JUDGE = distil.OUT  # runs/judge/judge_small.pt
CPU = torch.device("cpu")


class JudgeScore(torch.nn.Module):
    """The small judge with only its score: the part that guesses Florence-2's numbers was a training aid."""

    def __init__(self, model: distil.SmallJudge):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.score(self.model.seen(x))[:, 0]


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
    parts = sys.argv[1:] or ["finder", "cutter", "judge"]
    if "finder" in parts:
        export_finders()
    if "cutter" in parts:
        export_cutter()
    if "judge" in parts:
        export_judge()
    # The names the finder answers with, in its order: COCO's 80 kinds, and "face" for the finder we taught faces.
    (OUT / "kinds.json").write_text(json.dumps(finder.KINDS[: finder.COCO] + (["face"] if ready.TAUGHT.exists() else [])))
    for old in ("finder.onnx", "judge.json", "cutter.half.onnx", "finder.half.onnx"):  # files of earlier versions of the app
        (OUT / old).unlink(missing_ok=True)


def export_taught() -> None:
    """D-FINE nano taught faces: the file made on Colab (colab/dfine_faces_train.ipynb) is checked and copied."""
    from finder.train_own import listing

    print("finder (D-FINE nano, taught faces by us: finder/ready.py, docs/TEACHING_FACES.md):")
    path = OUT / "dfine.onnx"
    shutil.copyfile(ready.TAUGHT, path)
    run = session(path)
    shapes = {o.name: o.shape for o in run.get_outputs()}
    if [i.name for i in run.get_inputs()] != ["picture"] or shapes != {"scores": [1, 300, finder.COCO + 1], "boxes": [1, 300, 4]}:
        raise SystemExit(f"{ready.TAUGHT} is not a D-FINE nano with 81 kinds: it answers with {shapes}")
    things = faces = 0
    for item in listing()["exam"][:20]:
        with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
            x = (np.asarray(opened.convert("RGB").resize((ready.SIDE, ready.SIDE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        sure = 1 / (1 + np.exp(-run.run(["scores"], {"picture": x})[0][0]))
        is_face = sure.argmax(axis=-1) == finder.COCO
        things += int(((sure.max(axis=-1) > ready.MARK) & ~is_face).sum())
        faces += int(((sure.max(axis=-1) > ready.FACE_MARK) & is_face).sum())
    print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB  81 kinds, the last one faces | on 20 exam photos: {things} things above {ready.MARK}, {faces} faces above {ready.FACE_MARK}")
    (OUT / "yunet.onnx").unlink(missing_ok=True)  # the app no longer loads it


def export_finders() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if ready.TAUGHT.exists():
        export_taught()
        return
    print("finders (ready-made, not trained here: finder/ready.py):")
    path = OUT / "dfine.onnx"
    ready.export(path)
    print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB  D-FINE nano, 32-bit")
    # The same 20 exam photos through PyTorch and through the file. The two hand back the 300 guesses in a
    # different order, so each PyTorch guess above the pass mark is paired with the file's closest guess of its kind.
    from transformers import DFineForObjectDetection

    from finder.train_own import listing

    model = ready.Answers(DFineForObjectDetection.from_pretrained(ready.DFINE)).eval()
    run, gaps, counts = session(path), [], [0, 0]
    for item in listing()["exam"][:20]:
        with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
            x = (np.asarray(opened.convert("RGB").resize((ready.SIDE, ready.SIDE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        with torch.no_grad():
            scores, boxes = model(torch.from_numpy(x))
        got_scores, got_boxes = run.run(["scores", "boxes"], {"picture": x})
        guesses = lambda s, b: [(float(p.max()), int(p.argmax()), box) for p, box in zip(1 / (1 + np.exp(-s[0])), b[0]) if p.max() > ready.MARK]
        ours, theirs = guesses(scores.numpy(), boxes.numpy()), guesses(got_scores, got_boxes)
        counts[0], counts[1] = counts[0] + len(ours), counts[1] + len(theirs)
        for sure, kind, box in ours:
            near = [abs(sure - s) + float(np.abs(box - b).max()) for s, k, b in theirs if k == kind]
            gaps.append(min(near) if near else 1.0)
    print(f"  on 20 exam photos, guesses above {ready.MARK}: PyTorch {counts[0]}, the file {counts[1]}; largest difference in sureness and box together {max(gaps):.5f}")
    if not ready.YUNET.exists():
        raise SystemExit(f"{ready.YUNET} is not there: see the top of finder/ready.py for the one command that fetches it")
    shutil.copyfile(ready.YUNET, OUT / "yunet.onnx")
    print(f"  {(OUT / 'yunet.onnx').relative_to(ROOT)}  {ready.YUNET.stat().st_size / 1e6:.2f} MB  YuNet, as downloaded")


def export_cutter() -> None:
    print("cut-out model:")
    net, size = load_model(CUTTER, CPU)
    net = net.eval()
    cut_path = export(net, torch.zeros(1, 4, size, size), "cutter", ["answer"], any_size=True)
    run = session(cut_path)
    exam_photos, exam_boxes, strength = boxed.load("exam")
    x = to_input(np.asarray(exam_photos[:300]), np.asarray(exam_boxes[:300]), CPU)
    truth = np.asarray(strength[:300]) > 127
    with torch.no_grad():
        ours = net(x).numpy()
    started = time.perf_counter()
    theirs = np.concatenate([run.run(["answer"], {"picture": x[n : n + 1].numpy()})[0] for n in range(len(x))])
    per = (time.perf_counter() - started) / len(x)

    def iou(scores: np.ndarray) -> float:
        guess = scores[:, 0] > 0
        return float(((guess & truth).sum(axis=(1, 2)) / (guess | truth).sum(axis=(1, 2)).clip(min=1)).mean())

    print(f"  cut-out exam on 300 boxed things: PyTorch {iou(ours):.4f}, browser file {iou(theirs):.4f}; {per:.2f} s per cut-out on one thread")



def export_judge() -> None:
    print("judge:")
    small = JudgeScore(distil.Small.load(JUDGE, CPU).model).eval()
    judge_path = export(small, torch.zeros(1, 4, distil.SIZE, distil.SIZE), "judge", ["score"], any_size=False)
    run = session(judge_path)
    labels = read_labels()[-200:]  # the newest: stickers from generous finding
    pictures = np.stack([distil.small_picture(Image.open(ITEMS / f"{name}.webp").convert("RGBA")) for name, _ in labels])
    x = distil.to_input(pictures, CPU)
    with torch.no_grad():
        ours = torch.sigmoid(small(x)).numpy()
    started = time.perf_counter()
    theirs = np.concatenate([run.run(["score"], {"picture": x[n : n + 1].numpy()})[0] for n in range(len(x))])
    per = (time.perf_counter() - started) / len(x)
    theirs = 1 / (1 + np.exp(-theirs))
    flipped = int(((ours >= 0.5) != (theirs >= 0.5)).sum())
    print(f"  on {len(x)} stickers: biggest score difference from PyTorch {np.abs(ours - theirs).max():.3f}, keep/drop answers changed: {flipped}; {per:.2f} s per sticker on one thread")


if __name__ == "__main__":
    main()
