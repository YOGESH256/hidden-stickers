"""Write a finder trained with the official D-FINE code as the kind of file our app runs.

    python dfine_official_export.py REPO SETTINGS.yml WEIGHTS.pth OUT.onnx [PHOTO.jpg]

The official export adds a step that picks the boxes and names them. Our app does that itself
(site/app.js), so this writes the finder alone, with the same in and out as the file the app
has now: "picture" (1 x 3 x 640 x 640, pixels 0..1) in, "scores" (1 x 300 x kinds, before the
squash to 0..1) and "boxes" (1 x 300 x 4: centre x, centre y, width, height) out.

With a photo, the file is run on it next to the model itself and the largest difference is printed.
"""
import sys
from pathlib import Path

import torch


class Answers(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, picture: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(picture)
        return out["pred_logits"], out["pred_boxes"]


def main() -> None:
    repo, settings, weights, target = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    sys.path.insert(0, str(repo))
    from src.core import YAMLConfig

    cfg = YAMLConfig(settings, resume=weights)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    state = saved["ema"]["module"] if "ema" in saved else saved["model"]  # the smoothed copy is the one the official code marks
    cfg.model.load_state_dict(state)
    model = Answers(cfg.model.deploy()).eval()
    with torch.no_grad():
        scores, boxes = model(torch.zeros(1, 3, 640, 640))
    print(f"the finder answers with scores {tuple(scores.shape)} and boxes {tuple(boxes.shape)}")
    torch.onnx.export(model, (torch.zeros(1, 3, 640, 640),), target, input_names=["picture"], output_names=["scores", "boxes"], opset_version=17, dynamo=False)
    print(f"written: {target}  {Path(target).stat().st_size / 1e6:.1f} MB")
    if len(sys.argv) > 5:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image

        with Image.open(sys.argv[5]) as opened:
            x = (np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        with torch.no_grad():
            ours_scores, ours_boxes = model(torch.from_numpy(x))
        got_scores, got_boxes = ort.InferenceSession(target, providers=["CPUExecutionProvider"]).run(["scores", "boxes"], {"picture": x})
        best = lambda s: np.sort((1 / (1 + np.exp(-s[0]))).max(-1))[::-1][:20]  # the two may hand back the guesses in another order
        print(f"file against the model on one photo: largest difference among the 20 surest guesses {np.abs(best(ours_scores.numpy()) - best(got_scores)).max():.5f}; "
              f"guesses above 0.4: model {(best(ours_scores.numpy()) > 0.4).sum()}, file {(best(got_scores) > 0.4).sum()}")


if __name__ == "__main__":
    main()
