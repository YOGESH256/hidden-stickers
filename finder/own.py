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
# "Generous" finding: speak up when less sure, and look at the photo more than
# once. Finds far more (and more junk), so it needs a judge behind it.
GENEROUS_MARK = 0.2
WHOLE = (0.0, 0.0, 1.0, 1.0)
PIECES = [(x, y, x + 0.6, y + 0.6) for y in (0.0, 0.4) for x in (0.0, 0.4)]  # four overlapping pieces, each 60% wide and tall
EDGE = 0.02  # a box this close to a piece's inside edge is taken as cut through
SAME = 0.5  # two boxes of one sort overlapping this much are the same thing
# The newest finder that has been trained: round 3 (with faces), else round 1.
FACES = data.ROOT / "runs" / "finder_224_faces" / "best.pt"
DEFAULT = FACES if FACES.exists() else data.ROOT / "runs" / "finder_224" / "best.pt"


class Finder(nn.Module):
    """A U-Net that goes all the way down but only two steps back up, to the grid's size."""

    def __init__(self, outputs: int = OUTPUTS_EXTRA, size: int = SIZE):
        super().__init__()
        # The photo size this finder was trained at. A finder only works at that size:
        # it has learned how many pixels wide a thing of each size looks.
        self.size = size
        # Same layers as the cut-out model, so what that model learned can be
        # borrowed (see train_own.py). Its last two up-steps are left unused.
        self.net = UNet(num_classes=1)
        self.head = nn.Conv2d(128, outputs, 1)  # 128 numbers describe each grid cell at this depth

    def forward(self, x: torch.Tensor, deep: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """With `deep`, also gives the picture as it stands at the bottom of the way down:
        512 numbers for each square of a 14 x 14 grid. That is what a teacher's way of
        seeing is compared with while training (train_own.py --hint)."""
        skips = []
        for i, layer in enumerate(self.net.down):
            x = layer(x)
            if i < len(self.net.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        bottom = x
        for layer in self.net.up[:2]:  # 14 -> 28 -> 56 cells across
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        answer = self.head(x)  # shape: (photos, 83, 56, 56)
        return (answer, bottom) if deep else answer


def read_boxes(answer: torch.Tensor, pass_mark: float = PASS_MARK, most: int = 30) -> list[list[dict]]:
    """Grid answers -> for each photo, [{"box": (l, t, r, b) as shares 0..1, "kind", "sure"}], surest first."""
    sizes = answer[:, 1:3].sigmoid()
    kinds = answer[:, 3 : 3 + COCO].argmax(dim=1)
    rows, columns = answer.shape[-2:]  # the grid: 56 x 56 for a finder that sees 224 pixels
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
            cx, cy = (x + 0.5) / columns, (y + 0.5) / rows
            w, h = sizes[n, 0, y, x].item(), sizes[n, 1, y, x].item()
            box = (max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2))
            kind = int(kinds[n, y, x]) if fixed_kind is None else fixed_kind
            results[n].append({"box": box, "kind": kind, "sure": float(sure[n, y, x])})
    return [sorted(found, key=lambda f: f["sure"], reverse=True)[:most] for found in results]


def load(path: Path, dev: torch.device) -> Finder:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    # 83 outputs for rounds 1 and 2, 85 for round 3. The photo size it was trained at is saved with it.
    outputs, size = saved["model"]["head.weight"].shape[0], saved.get("size", SIZE)
    if saved.get("backbone"):  # a test finder with borrowed eyes (finder/borrowed.py)
        from . import borrowed

        model = borrowed.Finder(outputs=outputs, size=size, pretrained=False)
    else:
        model = Finder(outputs=outputs, size=size)
    model.load_state_dict(saved["model"])
    return model.to(dev).eval()


def sort_of(kind: int) -> str:
    return "face" if kind == FACE else "thing" if kind == THING else "coco"


def shared(a: tuple, b: tuple) -> float:
    """How much two boxes cover the same ground: 0.0 (apart) to 1.0 (identical)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0.0) * max(h, 0.0)
    together = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / together if together > 0 else 0.0


@torch.no_grad()
def find(model: Finder, image: Image.Image, dev: torch.device, pass_mark: float = PASS_MARK, pieces: bool = False) -> list[dict]:
    """Things in `image`, in the same form finder/find.py gives:
    [{"box": (left, top, right, bottom) in pixels, "label": "person"}], plus "sure".

    With `pieces` the finder also looks at four zoomed-in pieces of the photo.
    The model only ever sees a small picture (224 pixels, unless it was trained
    at another size), so a small thing in the whole photo
    is a blur; in a piece it is nearly twice as big. The whole photo is still
    looked at, for the big things a piece would cut through.
    """
    image = image.convert("RGB")
    views = [WHOLE] + (PIECES if pieces else [])
    crops = [
        np.asarray(image.crop((round(l * image.width), round(t * image.height), round(r * image.width), round(b * image.height))).resize((model.size, model.size), Image.Resampling.BILINEAR))
        for l, t, r, b in views
    ]
    x = data.to_model_input(torch.from_numpy(np.stack(crops)).to(dev))
    found = []
    for (l, t, r, b), in_view in zip(views, read_boxes(model(x), pass_mark)):
        for f in in_view:
            bl, bt, br, bb = f["box"]
            # A box touching an inside edge of a piece is a thing cut through: another view has it whole.
            if (bl < EDGE and l > 0) or (bt < EDGE and t > 0) or (br > 1 - EDGE and r < 1) or (bb > 1 - EDGE and b < 1):
                continue
            found.append({**f, "box": (l + bl * (r - l), t + bt * (b - t), l + br * (r - l), t + bb * (b - t))})
    kept: list[dict] = []
    for f in sorted(found, key=lambda f: f["sure"], reverse=True):
        # With pieces, the same thing is seen in more than one view, often under two names
        # ("cat" in one, "dog" in another): keep the surest box of each. With one view
        # nothing is seen twice, and two different things may well overlap this much.
        if not (pieces and any(sort_of(k["kind"]) == sort_of(f["kind"]) and shared(k["box"], f["box"]) >= SAME for k in kept)):
            kept.append(f)
    return [
        {
            "box": (round(f["box"][0] * image.width), round(f["box"][1] * image.height), round(f["box"][2] * image.width), round(f["box"][3] * image.height)),
            "label": KINDS[f["kind"]],
            "sure": f["sure"],
        }
        for f in kept
    ]


def main() -> None:
    from .find import draw

    parser = argparse.ArgumentParser(description="Find the things in a photo with our own finder")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--generous", action="store_true", help="lower pass mark, and also look at four zoomed-in pieces")
    args = parser.parse_args()

    dev = data.device()
    model = load(args.model, dev)
    with Image.open(args.photo) as opened:
        image = opened.convert("RGB")
    regions = find(model, image, dev, GENEROUS_MARK, pieces=True) if args.generous else find(model, image, dev)
    for region in regions:
        print(f"  {region['box']}  {region['label']}  (sure {region['sure']:.2f})")
    out = args.photo.with_name(f"{args.photo.stem}_found_own.png")
    draw(image, regions).save(out)
    print(f"{len(regions)} things, drawn on: {out}")


if __name__ == "__main__":
    main()
