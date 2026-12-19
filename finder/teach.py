"""Let Florence-2 be the teacher: write down the boxes it finds, for our finder to learn from.

    python -m finder.teach train        # the COCO photos we started with
    python -m finder.teach more         # the extra COCO photos (after --fetch)

This is called distillation: a big model's answers become the training
examples for a small one. COCO's own boxes only cover 80 kinds of thing and
have no faces. Florence-2 also boxes faces, clothes and odd objects, which
are exactly the "hidden stickers" we want our finder to notice.

Nothing is trained here. For each photo, Florence-2's boxes and names are
saved in data/coco/teacher_<set>.json. Safe to stop and run again: photos
already done are skipped.
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cutout import boxed, data

from . import own
from .train_own import MIN_SHARE, MIN_SIDE, MORE, MORE_LIST, listing, overlap

TASK = "<OD>"
EXTRA = 12  # at most this many of Florence-2's boxes are kept per photo
FACE_SHARE, FACE_SIDE = 0.004, 0.04  # faces may be smaller than other things and still be worth learning
# Florence-2 names about 460 different things. Not every one would make a sticker.
# Dropped: people (COCO already boxes them), parts of things, clothes being
# worn, furniture and buildings. Whatever is left is taught as "thing".
DROP_WORDS = (
    "human", "man", "woman", "boy", "girl", "person",
    "wheel", "tire", "windshield", "taillight", "headlamp", "license plate", "door", "window", "handle", "knob",
    "trousers", "jeans", "shorts", "skirt", "dress", "shirt", "top", "jacket", "coat", "suit", "uniform", "vestment",
    "clothing", "miniskirt", "footwear", "boot", "sock", "glove", "scarf", "swimwear", "brassiere",
    "cabinetry", "drawer", "cupboard", "shelf", "table", "desk", "countertop", "headboard", "cistern", "faucet", "bathtub",
    "sink", "fireplace", "stairs", "curtain", "blind", "wall", "floor", "ceiling", "towel", "blanket", "pillow", "cushion",
    "building", "house", "skyscraper", "tower", "awning", "fence", "street", "tree", "plant", "poster", "banner", "painting",
    "mirror", "plate", "box", "sign",
)


class Eyes:
    """Florence-2's way of seeing, as a second lesson for our finder.

    A model first turns a picture into numbers that describe it; everything it
    answers is read off those. Florence-2 has learned to do that from a great
    many pictures, our finder from a few thousand. So while training, each
    picture is also shown to Florence-2, and the finder is asked to describe
    it the same way: 768 numbers for each square of a 14 x 14 grid. No labels
    are needed, and Florence-2 itself is never part of the finder.
    """

    SIDE = 448  # shown at this size, Florence-2's grid is 14 x 14, the same as the bottom of our finder
    NUMBERS = 768

    def __init__(self, dev: torch.device):
        from . import find as florence_finder

        self.model, processor = florence_finder.load(dev)
        self.model.requires_grad_(False)
        picture = processor.image_processor
        self.mean = torch.tensor(picture.image_mean, device=dev).view(1, 3, 1, 1)
        self.spread = torch.tensor(picture.image_std, device=dev).view(1, 3, 1, 1)
        self.half = dev.type == "cuda"

    @torch.no_grad()
    def describe(self, pictures: torch.Tensor) -> torch.Tensor:
        """Pictures as our own models read them (cutout.data.to_model_input) -> (how many, 768, 14, 14).

        Each square's numbers are brought to the same scale (average 0, spread 1),
        so no single large number decides the lesson.
        """
        shown = pictures.float() * 0.25 + 0.5  # back to plain 0..1 colours
        shown = F.interpolate(shown, size=(self.SIDE, self.SIDE), mode="bilinear", align_corners=False)
        shown = (shown - self.mean) / self.spread
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            rows = self.model.get_image_features(pixel_values=shown).pooler_output
        # Row 0 is the average of the whole picture; rows 1 to 196 are the squares, left to right, top to bottom.
        squares = F.layer_norm(rows[:, 1:].float(), (self.NUMBERS,))
        side = int(squares.shape[1] ** 0.5)
        return squares.transpose(1, 2).reshape(len(pictures), self.NUMBERS, side, side).contiguous()


def lessons(which: str) -> np.ndarray:
    """Florence-2's boxes for one set of photos, as extra training boxes.

    One row of EXTRA slots per photo, each (centre x, centre y, width, height,
    kind) as shares of the photo, kind being own.FACE or own.THING; -1 marks
    an empty slot. A Florence-2 box is left out when COCO already has a box
    in that place: people drew COCO's boxes, so they are trusted more.
    """
    teacher = json.loads((boxed.COCO / f"teacher_{which}.json").read_text())
    known = set(own.KINDS[: own.COCO])
    rows = []
    # The extra photos keep their own list, in the same order as their stored photos.
    listed = json.loads(MORE_LIST.read_text()) if which == "more" else listing()[which]
    for item in listed:
        coco = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]]
        kept: list[tuple] = []
        boxes = sorted(teacher.get(item["file"], []), key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]), reverse=True)
        for found in boxes:
            left, top, right, bottom = found["box"]
            w, h, name = right - left, bottom - top, found["label"].lower()
            if name == "human face":
                kind, big_enough = own.FACE, w * h >= FACE_SHARE and min(w, h) >= FACE_SIDE
            elif name in known or any(word in name.replace("/", " ").replace("&", " ").split() or word == name for word in DROP_WORDS):
                continue
            else:
                kind, big_enough = own.THING, w * h >= MIN_SHARE and min(w, h) >= MIN_SIDE
            box = (left, top, right, bottom)
            if not big_enough or any(overlap(box, other) >= 0.5 for other in coco) or any(overlap(box, other[:4]) >= 0.7 for other in kept):
                continue
            kept.append((left, top, right, bottom, kind))
        row = np.full((EXTRA, 5), -1, dtype=np.float32)
        for slot, (left, top, right, bottom, kind) in enumerate(kept[:EXTRA]):
            row[slot] = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top, kind)
        rows.append(row)
    return np.stack(rows)


def boxed_by_teacher(which: str) -> np.ndarray:
    """For each photo of the set, in the same order as lessons(): has Florence-2 looked at it yet?"""
    teacher = json.loads((boxed.COCO / f"teacher_{which}.json").read_text())
    listed = json.loads(MORE_LIST.read_text()) if which == "more" else listing()[which]
    return np.array([item["file"] in teacher for item in listed], dtype=bool)


def photo_files(which: str) -> list:
    if which == "more":
        return [MORE / item["file"] for item in json.loads(MORE_LIST.read_text())]
    return [boxed.COCO / "val2017" / item["file"] for item in listing()[which]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Save Florence-2's boxes as lessons for our finder")
    parser.add_argument("which", choices=("train", "more", "exam"))
    args = parser.parse_args()

    out = boxed.COCO / f"teacher_{args.which}.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    files = [f for f in photo_files(args.which) if f.name not in done]
    print(f"{len(done)} photos already done, {len(files)} to go", flush=True)
    if not files:
        return
    from . import find as florence_finder  # only here: reading saved lessons must not need Florence-2 installed

    dev = data.device()
    florence, processor = florence_finder.load(dev)
    started = time.perf_counter()
    for n, file in enumerate(files, start=1):
        with Image.open(file) as opened:
            image = opened.convert("RGB")
        found = florence_finder.find(florence, processor, image, TASK, dev)
        # Boxes are kept as shares of the photo, like the finder's own training boxes.
        done[file.name] = [
            {"box": [b[0] / image.width, b[1] / image.height, b[2] / image.width, b[3] / image.height], "label": f["label"]}
            for f in found
            for b in [f["box"]]
        ]
        if n % 25 == 0 or n == len(files):
            out.write_text(json.dumps(done))
            spent = time.perf_counter() - started
            print(f"{n}/{len(files)}  {spent / n:.1f} s per photo, about {spent / n * (len(files) - n) / 60:.0f} min left", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
