"""Write the ready-made finder D-FINE nano as a 16-bit ONNX file for a browser test, and check the file against PyTorch.

    PYTHONPATH=. python scripts/diagnostics/export_dfine.py

Written to runs/dfine_test/ (not site/models: the live app is not touched):

    dfine_n_640_32.onnx   as exported, 32-bit numbers
    dfine_n_640.onnx      the same with 16-bit numbers stored, like our other browser models
    kinds.json            its 80 names, in order

In: "picture", 1 x 3 x 640 x 640, plain 0..1 pixels. Out: "scores", 1 x 300 x 80
(before the squash to 0..1) and "boxes", 1 x 300 x 4 (centre x, centre y, width,
height as shares of the photo): 300 guesses a photo.
"""
import json
import time
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from transformers import DFineForObjectDetection

from cutout import boxed, data
from finder.train_own import listing

NAME = "ustc-community/dfine-nano-coco"
SIDE = 640
OUT = data.ROOT / "runs" / "dfine_test"


class Answers(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, picture: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(pixel_values=picture)
        return out.logits, out.pred_boxes


def pixels(file: str) -> np.ndarray:
    """One exam photo as the model wants it: 1 x 3 x 640 x 640, 0..1."""
    with Image.open(boxed.COCO / "val2017" / file) as opened:
        small = np.asarray(opened.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))
    return (small.transpose(2, 0, 1)[None] / 255).astype(np.float32)


def session(path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main() -> None:
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    OUT.mkdir(parents=True, exist_ok=True)
    model = Answers(DFineForObjectDetection.from_pretrained(NAME).eval())
    print(f"{NAME}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} million numbers | torch {torch.__version__}, onnx {onnx.__version__}, onnxruntime {ort.__version__}")
    wide, narrow = OUT / "dfine_n_640_32.onnx", OUT / "dfine_n_640.onnx"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.onnx.export(model, (torch.zeros(1, 3, SIDE, SIDE),), str(wide), input_names=["picture"], output_names=["scores", "boxes"], opset_version=17, dynamo=False)
    print(f"export: done, {len(caught)} warnings")
    for kind in sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:150]}" for w in caught}):
        print(f"  warning: {kind}")
    onnx.checker.check_model(str(wide))
    graph = onnx.load(str(wide))
    kinds = sorted({node.op_type for node in graph.graph.node})
    print(f"  {wide.name}: {wide.stat().st_size / 1e6:.1f} MB, {len(graph.graph.node)} steps, kinds of step: {', '.join(kinds)}")
    half = OnnxModel(convert_float_to_float16(graph, keep_io_types=True))
    # The converter adds its "32-bit in, 16-bit inside" steps at the end of the list; put every step after the ones it needs.
    half.topological_sort()
    onnx.save(half.model, str(narrow))
    onnx.checker.check_model(str(narrow))
    print(f"  {narrow.name}: {narrow.stat().st_size / 1e6:.1f} MB (16-bit numbers; 32-bit in and out)")
    (OUT / "kinds.json").write_text(json.dumps([model.model.config.id2label[i] for i in range(len(model.model.config.id2label))]))

    files = [item["file"] for item in listing()["exam"]][:20]
    for path in (wide, narrow):
        run, worst_score, worst_box, same, spent = session(path), 0.0, 0.0, 0, 0.0
        for file in files:
            x = pixels(file)
            with torch.no_grad():
                scores, boxes = model(torch.from_numpy(x))
            started = time.perf_counter()
            got_scores, got_boxes = run.run(["scores", "boxes"], {"picture": x})
            spent += time.perf_counter() - started
            ours, theirs = scores.sigmoid().numpy(), 1 / (1 + np.exp(-got_scores))
            worst_score, worst_box = max(worst_score, float(np.abs(ours - theirs).max())), max(worst_box, float(np.abs(boxes.numpy() - got_boxes).max()))
            keep = lambda s: {(int(q), int(k)) for q, k in zip(*np.where(s[0] > 0.3))}
            same += keep(ours) == keep(theirs)
        print(f"  {path.name} against PyTorch on {len(files)} exam photos: largest difference in a score {worst_score:.5f}, in a box side {worst_box:.5f} (shares of the photo); "
              f"same set of guesses above 0.3 on {same} of {len(files)}; {spent / len(files) * 1000:.0f} ms a photo here on 4 processor threads")


if __name__ == "__main__":
    main()
