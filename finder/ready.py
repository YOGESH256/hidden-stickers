"""The ready-made finders the app uses: D-FINE nano for things, YuNet for faces.

    python -m finder.ready party.jpg

Our own finder (finder/own.py) found about half of the sticker-size things in photos
it had not seen, and six attempts to teach it better changed little (docs/JOURNEY.md).
D-FINE nano, a finder of the same small size made and trained by specialists, finds
nearly nine in ten of them in one look. So the app finds with it, and cuts out and
judges with our own models as before.

    D-FINE nano   ustc-community/dfine-nano-coco, 3.8 million numbers, Apache 2.0.
                  Knows COCO's 80 kinds of thing. One look at the photo squeezed to
                  640 x 640. It hands back 300 guesses: a score per kind and a box.
    YuNet         OpenCV's small face finder, 0.23 MB, MIT. D-FINE nano knows no
                  faces, and a head sticker needs a face box. Get the file once:

      curl -L -o data/downloads/yunet/face_detection_yunet_2023mar.onnx \\
        https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

Neither is trained here. site/app.js does the same finding in the browser; the numbers
at the top of this file and of that one must stay in step.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cutout import data

from . import own

DFINE = "ustc-community/dfine-nano-coco"
SIDE = 640  # the picture size D-FINE nano was trained at
MARK = 0.4  # how sure D-FINE nano must be of a guess for it to be used
INSIDE = 0.7  # a box with this share of its area inside a surer box of the same kind is dropped
YUNET = data.DOWNLOADS / "yunet" / "face_detection_yunet_2023mar.onnx"
YUNET_SIDE, YUNET_MARK, YUNET_SAME = 640, 0.7, 0.3  # its picture size, its pass mark, how much two boxes on one face overlap


class Answers(torch.nn.Module):
    """D-FINE nano with only what the app reads: for each of its 300 guesses, a score per kind and a box."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, picture: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(pixel_values=picture)
        return out.logits, out.pred_boxes


def export(path: Path) -> None:
    """Write D-FINE nano as an ONNX file a browser can run: "picture" (1 x 3 x 640 x 640, pixels 0..1) in,
    "scores" (1 x 300 x 80, before the squash to 0..1) and "boxes" (1 x 300 x 4: centre x, centre y, width, height) out.

    Kept in 32-bit numbers: that file gives exactly PyTorch's answers in the browser. With 16-bit
    numbers it is half the size, but how sure it says it is shifts by up to 0.06.
    """
    from transformers import DFineForObjectDetection

    # .eval() on the wrapper too: the exporter puts a model back in the mode its outermost part was in.
    model = Answers(DFineForObjectDetection.from_pretrained(DFINE)).eval()
    torch.onnx.export(model, (torch.zeros(1, 3, SIDE, SIDE),), str(path), input_names=["picture"], output_names=["scores", "boxes"], opset_version=17, dynamo=False)


def faces(session, image: Image.Image, least: float = YUNET_MARK) -> list[tuple[float, tuple]]:
    """YuNet's faces: [(sureness, (left, top, right, bottom) as shares of the photo)], surest first.

    The photo is fitted into 640 x 640 without stretching. YuNet wants blue, green, red at 0..255.
    For each cell of three grids it says "a face is centred near here" and gives that face's box.
    """
    scale = YUNET_SIDE / max(image.size)
    w, h = round(image.width * scale), round(image.height * scale)
    page = np.zeros((YUNET_SIDE, YUNET_SIDE, 3), dtype=np.float32)
    page[:h, :w] = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)[:, :, ::-1]
    out = dict(zip([o.name for o in session.get_outputs()], session.run(None, {"input": page.transpose(2, 0, 1)[None]})))
    found = []
    for stride in (8, 16, 32):
        cells = YUNET_SIDE // stride
        sure = np.sqrt(np.clip(out[f"cls_{stride}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{stride}"][0, :, 0], 0, 1))
        for i in np.where(sure > least)[0]:
            row, col = divmod(int(i), cells)
            dx, dy, dw, dh = out[f"bbox_{stride}"][0, i]
            cx, cy, bw, bh = (col + dx) * stride, (row + dy) * stride, np.exp(dw) * stride, np.exp(dh) * stride
            found.append((float(sure[i]), (float((cx - bw / 2) / w), float((cy - bh / 2) / h), float((cx + bw / 2) / w), float((cy + bh / 2) / h))))
    kept: list[tuple[float, tuple]] = []
    for f in sorted(found, reverse=True):  # of the boxes on one face, the surest
        if all(own.shared(f[1], k[1]) < YUNET_SAME for k in kept):
            kept.append(f)
    return kept


class Finders:
    """Both finders, loaded once."""

    def __init__(self, dev: torch.device):
        import onnxruntime as ort
        from transformers import DFineForObjectDetection

        if not YUNET.exists():
            raise SystemExit(f"{YUNET} is not there: see the top of finder/ready.py for the one command that fetches it")
        self.dev = dev
        self.dfine = DFineForObjectDetection.from_pretrained(DFINE).to(dev).eval()
        self.yunet = ort.InferenceSession(str(YUNET), providers=["CPUExecutionProvider"])

    @torch.no_grad()
    def find(self, image: Image.Image, mark: float = MARK, inside: float = INSIDE) -> list[dict]:
        """Things and faces in `image`, in the form finder/own.py's find gives:
        [{"box": (left, top, right, bottom) in pixels, "label": "person", "sure": 0.93}], surest first."""
        image = image.convert("RGB")
        W, H = image.size
        x = torch.from_numpy(np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR))).to(self.dev).permute(2, 0, 1)[None].float() / 255
        out = self.dfine(pixel_values=x)
        sure, kind = out.logits[0].sigmoid().max(dim=-1)
        found = [{"box": (max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)), "label": own.KINDS[k], "sure": p}
                 for p, k, (cx, cy, w, h) in zip(sure.tolist(), kind.tolist(), out.pred_boxes[0].tolist()) if p > mark]
        found += [{"box": box, "label": "face", "sure": p} for p, box in faces(self.yunet, image)]
        area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        kept: list[dict] = []
        for f in sorted(found, key=lambda f: f["sure"], reverse=True):
            # A box that lies mostly inside a surer box of the same kind is a part of that thing, or the same thing again.
            part = f["label"] != "face" and any(
                k["label"] == f["label"] and area((max(f["box"][0], k["box"][0]), max(f["box"][1], k["box"][1]), min(f["box"][2], k["box"][2]), min(f["box"][3], k["box"][3]))) >= inside * area(f["box"])
                for k in kept
            )
            if not part:
                kept.append(f)
        return [{"box": (round(f["box"][0] * W), round(f["box"][1] * H), round(f["box"][2] * W), round(f["box"][3] * H)), "label": f["label"], "sure": f["sure"]} for f in kept]


def load(dev: torch.device) -> Finders:
    return Finders(dev)


def main() -> None:
    from .find import draw

    parser = argparse.ArgumentParser(description="Find the things and faces in a photo with the ready-made finders")
    parser.add_argument("photo", type=Path)
    args = parser.parse_args()
    finders = load(data.device())
    with Image.open(args.photo) as opened:
        image = opened.convert("RGB")
    regions = finders.find(image)
    for region in regions:
        print(f"  {region['box']}  {region['label']}  (sure {region['sure']:.2f})")
    out = args.photo.with_name(f"{args.photo.stem}_found_ready.png")
    draw(image, regions).save(out)
    print(f"{len(regions)} things, drawn on: {out}")


if __name__ == "__main__":
    main()
