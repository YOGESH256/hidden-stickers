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
    # .eval() on the wrapper too: the exporter puts a model back in the mode its outermost part was in,
    # and a wrapper left in training mode would switch the whole finder to training mode after the export.
    model = Answers(DFineForObjectDetection.from_pretrained(NAME)).eval()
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

    # The two runtimes hand back the 300 guesses in a different order, so guesses are paired, the closest first.
    files = [item["file"] for item in listing()["exam"]][:20]

    def listed(scores: np.ndarray, boxes: np.ndarray, least: float) -> list[tuple]:
        sure = 1 / (1 + np.exp(-scores[0]))
        return [(float(sure[q].max()), int(sure[q].argmax()), boxes[0][q]) for q in range(len(sure)) if sure[q].max() > least]

    for path in (wide, narrow):
        run, score_gaps, side_gaps, counts, spent = session(path), [], [], [0, 0, 0], 0.0
        for file in files:
            x = pixels(file)
            with torch.no_grad():
                scores, boxes = model(torch.from_numpy(x))
            started = time.perf_counter()
            got_scores, got_boxes = run.run(["scores", "boxes"], {"picture": x})
            spent += time.perf_counter() - started
            ours, theirs = listed(scores.numpy(), boxes.numpy(), 0.3), listed(got_scores, got_boxes, 0.05)
            pairs = sorted((abs(a[0] - b[0]) + float(np.abs(a[2] - b[2]).max()), i, j) for i, a in enumerate(ours) for j, b in enumerate(theirs) if a[1] == b[1] and float(np.abs(a[2] - b[2]).max()) < 0.1)
            used_i, used_j = set(), set()
            for _, i, j in pairs:
                if i not in used_i and j not in used_j:
                    used_i.add(i), used_j.add(j)
                    score_gaps.append(abs(ours[i][0] - theirs[j][0]))
                    side_gaps.append(float(np.abs(ours[i][2] - theirs[j][2]).max()))
            counts[0], counts[1], counts[2] = counts[0] + len(ours), counts[1] + sum(g[0] > 0.3 for g in theirs), counts[2] + len(used_i)
        print(f"  {path.name} against PyTorch on {len(files)} exam photos, guesses above 0.3: PyTorch {counts[0]}, this file {counts[1]}, paired {counts[2]}; "
              f"largest difference in sureness {max(score_gaps):.5f} (middle {np.median(score_gaps):.5f}), in a box number {max(side_gaps):.5f}; {spent / len(files) * 1000:.0f} ms a photo here on 4 processor threads")

if __name__ == "__main__":
    main()
