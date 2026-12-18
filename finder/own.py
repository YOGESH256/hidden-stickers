"""Our own finder: where are the things in this photo? (replaces Florence-2 in the browser version)

    python -m finder.own party.jpg

The same U-Net as the cut-out model, asked a different question. It looks at
the whole photo, shrunk to 224 x 224, and lays a 56 x 56 grid over it. (The
cut-out model paints its answer at full size. The finder stops painting at
the grid's size, a quarter of the photo's, which makes it nearly twice as
fast.) For every cell of the grid it gives:

    1 number    "is a thing centred in this cell?"
    2 numbers   that thing's width and height, as shares of the photo
    80 numbers  which kind of thing it is (person, cat, cup, ...)

Reading the answer: take every cell that is more sure than its neighbours
and above a pass mark, and draw the box of that width and height around it.

This way of finding things is known as CenterNet ("Objects as Points",
Zhou et al., 2019). It was chosen because it needs nothing our U-Net cannot
already do: it is just three more pictures to paint.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from cutout import data
from cutout.model import UNet

SIZE = 224  # the photo is squeezed to this before the model sees it
STRIDE = 4  # one grid cell covers 4 x 4 pixels
GRID = SIZE // STRIDE
KINDS = [  # COCO's 80 kinds of thing, in COCO's own order
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]
COCO = len(KINDS)  # the 80 kinds above
# Round 3 adds two things COCO never boxes, learned from Florence-2's boxes
# (finder/teach.py). Each has its own "is one centred here?" picture.
FACE, THING = COCO, COCO + 1
KINDS = KINDS + ["face", "thing"]
OUTPUTS = 3 + COCO  # rounds 1 and 2: centre, width, height, then one per COCO kind
OUTPUTS_EXTRA = OUTPUTS + 2  # round 3: also "a face is centred here" and "some other thing is centred here"
PASS_MARK = 0.3
DEFAULT = data.ROOT / "runs" / "finder_224" / "best.pt"


class Finder(nn.Module):
    """A U-Net that goes all the way down but only two steps back up, to the grid's size."""

    def __init__(self, outputs: int = OUTPUTS_EXTRA):
        super().__init__()
        # Same layers as the cut-out model, so what that model learned can be
        # borrowed (see train_own.py). Its last two up-steps are left unused.
        self.net = UNet(num_classes=1)
        self.head = nn.Conv2d(128, outputs, 1)  # 128 numbers describe each grid cell at this depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, layer in enumerate(self.net.down):
            x = layer(x)
            if i < len(self.net.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for layer in self.net.up[:2]:  # 14 -> 28 -> 56 cells across
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        return self.head(x)  # shape: (photos, 83, 56, 56)


def read_boxes(answer: torch.Tensor, pass_mark: float = PASS_MARK, most: int = 30) -> list[list[dict]]:
    """Grid answers -> for each photo, [{"box": (l, t, r, b) as shares 0..1, "kind", "sure"}], surest first."""
    sizes = answer[:, 1:3].sigmoid()
    kinds = answer[:, 3 : 3 + COCO].argmax(dim=1)
    # Each "centre" picture is read the same way. The first is for COCO's
    # kinds; a round 3 finder has two more, for faces and for other things.
    pictures = [(answer[:, 0], None)]
    if answer.shape[1] >= OUTPUTS_EXTRA:
        pictures += [(answer[:, OUTPUTS], FACE), (answer[:, OUTPUTS + 1], THING)]
    results: list[list[dict]] = [[] for _ in range(answer.shape[0])]
    for scores, fixed_kind in pictures:
        sure = scores.sigmoid()
        # A cell counts only if no neighbour in its 3 x 3 patch is surer: one answer per thing.
        peak = (sure == F.max_pool2d(sure[:, None], 3, stride=1, padding=1)[:, 0]) & (sure > pass_mark)
        for n, y, x in torch.nonzero(peak).tolist():
            cx, cy = (x + 0.5) / GRID, (y + 0.5) / GRID
            w, h = sizes[n, 0, y, x].item(), sizes[n, 1, y, x].item()
            box = (max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2))
            kind = int(kinds[n, y, x]) if fixed_kind is None else fixed_kind
            results[n].append({"box": box, "kind": kind, "sure": float(sure[n, y, x])})
    return [sorted(found, key=lambda f: f["sure"], reverse=True)[:most] for found in results]


def load(path: Path, dev: torch.device) -> Finder:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Finder(outputs=saved["model"]["head.weight"].shape[0])  # 83 for rounds 1 and 2, 85 for round 3
    model.load_state_dict(saved["model"])
    return model.to(dev).eval()


@torch.no_grad()
def find(model: Finder, image: Image.Image, dev: torch.device, pass_mark: float = PASS_MARK) -> list[dict]:
    """Things in `image`, in the same form finder/find.py gives:
    [{"box": (left, top, right, bottom) in pixels, "label": "person"}], plus "sure"."""
    small = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    x = data.to_model_input(torch.from_numpy(small.copy()).unsqueeze(0).to(dev))
    found = read_boxes(model(x), pass_mark)[0]
    return [
        {
            "box": (round(f["box"][0] * image.width), round(f["box"][1] * image.height), round(f["box"][2] * image.width), round(f["box"][3] * image.height)),
            "label": KINDS[f["kind"]],
            "sure": f["sure"],
        }
        for f in found
    ]


def main() -> None:
    from .find import draw

    parser = argparse.ArgumentParser(description="Find the things in a photo with our own finder")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    args = parser.parse_args()

    dev = data.device()
    model = load(args.model, dev)
    with Image.open(args.photo) as opened:
        image = opened.convert("RGB")
    regions = find(model, image, dev)
    for region in regions:
        print(f"  {region['box']}  {region['label']}  (sure {region['sure']:.2f})")
    out = args.photo.with_name(f"{args.photo.stem}_found_own.png")
    draw(image, regions).save(out)
    print(f"{len(regions)} things, drawn on: {out}")


if __name__ == "__main__":
    main()
