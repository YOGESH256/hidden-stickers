"""The finder the app uses: D-FINE nano, taught by us to find faces as well as its 80 kinds of thing.

    python -m finder.ready party.jpg

Our own finder (finder/own.py) found about half of the sticker-size things in photos
it had not seen, and six attempts to teach it better changed little (docs/JOURNEY.md).
D-FINE nano, a finder of the same small size made and trained by specialists, finds
nearly nine in ten of them in one look. So the app finds with it, and cuts out and
judges with our own models as before.

    D-FINE nano   3.8 million numbers, Apache 2.0. Knows COCO's 80 kinds of thing. One
                  look at the photo squeezed to 640 x 640. It hands back 300 guesses: a
                  score per kind and a box.
    taught faces  D-FINE nano knew no faces, and a head sticker needs a face box. In
                  December 2026 we trained it further with its makers' code so that it
                  answers with an 81st kind, "face" (docs/TEACHING_FACES.md). That file,
                  made on Colab, is expected at data/downloads/dfine_faces/dfine_faces.onnx.
                  It finds faces as well as YuNet does, and about 1.5 points fewer of
                  the 80 kinds than the makers' model.
    YuNet         OpenCV's small face finder, 0.23 MB, MIT. It drew the face boxes the
                  lessons were made from. If the taught file is not there, this module
                  falls back to the makers' D-FINE nano with YuNet for faces, which is
                  what the app ran until 21 December 2026. To get YuNet:

      curl -L -o data/downloads/yunet/face_detection_yunet_2023mar.onnx \\
        https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

site/app.js does the same finding in the browser; the numbers at the top of this file
and of that one must stay in step.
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
FACE_IN, FACE_OUT = 0.8, 0.6  # ... unless it is another person: see another_person in Finders.find
YUNET = data.DOWNLOADS / "yunet" / "face_detection_yunet_2023mar.onnx"
YUNET_SIDE, YUNET_MARK, YUNET_SAME = 640, 0.7, 0.3  # its picture size, its pass mark, how much two boxes on one face overlap
TAUGHT = data.DOWNLOADS / "dfine_faces" / "dfine_faces.onnx"  # D-FINE nano taught faces: 81 kinds, the last one "face"
FACE_MARK, FACE_SAME = 0.3, 0.3  # how sure the taught finder must be of a face, and how much two boxes on one face overlap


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
    """The finder, loaded once: the taught D-FINE nano if its file is here, else the makers' with YuNet for faces."""

    def __init__(self, dev: torch.device):
        import onnxruntime as ort

        self.dev = dev
        self.taught = ort.InferenceSession(str(TAUGHT), providers=["CPUExecutionProvider"]) if TAUGHT.exists() else None
        if self.taught is not None:
            return
        from transformers import DFineForObjectDetection

        if not YUNET.exists():
            raise SystemExit(f"{YUNET} is not there: see the top of finder/ready.py for the one command that fetches it")
        self.dfine = DFineForObjectDetection.from_pretrained(DFINE).to(dev).eval()
        self.yunet = ort.InferenceSession(str(YUNET), providers=["CPUExecutionProvider"])

    @torch.no_grad()
    def find(self, image: Image.Image, mark: float = MARK, inside: float = INSIDE, behind: bool = True) -> list[dict]:
        """Things and faces in `image`, in the form finder/own.py's find gives:
        [{"box": (left, top, right, bottom) in pixels, "label": "person", "sure": 0.93}], surest first."""
        image = image.convert("RGB")
        W, H = image.size
        pixels = np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR))
        if self.taught is not None:
            scores, boxes = self.taught.run(["scores", "boxes"], {"picture": (pixels.transpose(2, 0, 1)[None] / 255).astype(np.float32)})
            sure, kind, boxes = (1 / (1 + np.exp(-scores[0]))).max(axis=-1).tolist(), scores[0].argmax(axis=-1).tolist(), boxes[0].tolist()
        else:
            out = self.dfine(pixel_values=torch.from_numpy(pixels).to(self.dev).permute(2, 0, 1)[None].float() / 255)
            sure, kind = (values.tolist() for values in out.logits[0].sigmoid().max(dim=-1))
            boxes = out.pred_boxes[0].tolist()
        names = own.KINDS[: own.COCO] + ["face"]  # the taught finder's 81st kind
        found = [{"box": (max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)), "label": names[k], "sure": p}
                 for p, k, (cx, cy, w, h) in zip(sure, kind, boxes) if p > (FACE_MARK if names[k] == "face" else mark)]
        if self.taught is None:
            found += [{"box": box, "label": "face", "sure": p} for p, box in faces(self.yunet, image)]
        found.sort(key=lambda f: f["sure"], reverse=True)
        area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        within = lambda a, b: area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))) / max(area(a), 1e-9)  # share of a that lies in b
        faces_kept: list[dict] = []
        for f in found:  # of two boxes on one face, the surer stays
            if f["label"] == "face" and not any(own.shared(f["box"], k["box"]) >= FACE_SAME for k in faces_kept):
                faces_kept.append(f)

        # A box that lies mostly inside a surer box of the same kind is a part of that thing, or the same thing again.
        kept, dropped = [], []
        for f in found:
            if f["label"] == "face":
                if any(f is k for k in faces_kept):
                    kept.append(f)
            elif any(k["label"] == f["label"] and within(f["box"], k["box"]) >= inside for k in kept):
                dropped.append(f)
            else:
                kept.append(f)

        def another_person(f: dict) -> bool:
            """Someone sitting behind another person: the box holds a face, every box it lies in holds a different face
            too, and no person already kept is the one with this face. Half a person has no second face to show."""
            mine = [a for a in faces_kept if within(a["box"], f["box"]) >= FACE_IN]
            has_another = lambda k: any(within(b["box"], k["box"]) >= FACE_IN and within(b["box"], f["box"]) < FACE_OUT for b in faces_kept)
            holds_mine = lambda k: any(within(a["box"], k["box"]) >= FACE_IN for a in mine)
            return bool(mine) and all(has_another(k) or (within(f["box"], k["box"]) < inside and not holds_mine(k)) for k in kept if k["label"] == "person")

        for f in dropped:
            if behind and f["label"] == "person" and another_person(f):
                kept.append(f)
        kept.sort(key=lambda f: f["sure"], reverse=True)
        return [{"box": (round(f["box"][0] * W), round(f["box"][1] * H), round(f["box"][2] * W), round(f["box"][3] * H)), "label": f["label"], "sure": f["sure"]} for f in kept]


def load(dev: torch.device) -> Finders:
    return Finders(dev)


def main() -> None:
    from .find import draw

    parser = argparse.ArgumentParser(description="Find the things and faces in a photo as the app does")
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
