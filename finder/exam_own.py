"""Final exam for our own finder, next to Florence-2.

    python -m finder.exam_own
    python -m finder.exam_own --florence 150      # also run Florence-2 on 150 of the photos

Uses the 500 COCO photos set aside and never trained on. A box counts as
right when it overlaps a true box by half or more.

    found   of the true things, the share that got a right box
    right   of the boxes the finder drew, the share that are right

"found" is also split by how much of the photo a thing covers, because for
stickers the big, main things matter most.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cutout import boxed, data

from . import own
from .train_own import MIN_SHARE, MIN_SIDE, listing, load, overlap

SIZES = (("small, 1 to 5% of the photo", 0.01, 0.05), ("medium, 5 to 20%", 0.05, 0.20), ("large, over 20%", 0.20, 1.01))


def tally(guesses: list[list[tuple]], truths: list[list[tuple]]) -> dict:
    """Scores for one finder. Boxes are (left, top, right, bottom) as shares of the photo."""
    found = {name: [0, 0] for name, _, _ in SIZES}  # name -> [found, total]
    right = proposed = 0
    for guess, truth in zip(guesses, truths):
        proposed += len(guess)
        right += sum(any(overlap(t, g) >= 0.5 for t in truth) for g in guess)
        for t in truth:
            share = (t[2] - t[0]) * (t[3] - t[1])
            name = next(n for n, low, high in SIZES if low <= share < high)
            found[name][1] += 1
            found[name][0] += any(overlap(t, g) >= 0.5 for g in guess)
    total = sum(v[1] for v in found.values())
    return {
        "found": sum(v[0] for v in found.values()) / max(total, 1),
        "right": right / max(proposed, 1),
        "per photo": proposed / max(len(guesses), 1),
        "by size": {name: (v[0] / max(v[1], 1), v[1]) for name, v in found.items()},
    }


def show(name: str, result: dict) -> None:
    print(f"{name}: found {result['found']:.0%} of things, {result['right']:.0%} of its boxes right, {result['per photo']:.1f} boxes per photo")
    for size, (share, count) in result["by size"].items():
        print(f"    {size:30s} found {share:.0%} of {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score our own finder")
    parser.add_argument("--model", type=Path, default=own.DEFAULT)
    parser.add_argument("--florence", type=int, default=0, help="also score Florence-2 on this many of the photos (about 3 s each)")
    args = parser.parse_args()

    dev = data.device()
    photos, boxes = load("exam")
    truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in photo if kind >= 0] for photo in boxes]
    model = own.load(args.model, dev)
    ours, extra = [], 0
    with torch.no_grad():
        for start in range(0, len(photos), 32):
            x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[start : start + 32])).to(dev))
            x = F.interpolate(x, size=(own.SIZE, own.SIZE), mode="bilinear", align_corners=False)
            for found in own.read_boxes(model(x)):
                # COCO has no boxes for faces or "other things", so those guesses
                # cannot be marked right or wrong here: they are counted apart.
                ours.append([g["box"] for g in found if g["kind"] < own.COCO])
                extra += sum(g["kind"] >= own.COCO for g in found)
    print(f"{len(photos)} exam photos, {sum(len(t) for t in truths)} true things")
    if extra:
        print(f"(plus {extra / len(photos):.1f} face and other-thing boxes per photo, which this exam cannot mark)")
    show("our finder", tally(ours, truths))

    if args.florence:
        from . import find as florence_finder

        picks = np.random.default_rng(0).choice(len(photos), min(args.florence, len(photos)), replace=False)
        files = [item["file"] for item in listing()["exam"]]
        florence, processor = florence_finder.load(dev)
        theirs = []
        for count, n in enumerate(picks, start=1):
            with Image.open(boxed.COCO / "val2017" / files[n]) as opened:
                image = opened.convert("RGB")
            found = florence_finder.find(florence, processor, image, "<OD>", dev)
            shares = [(l / image.width, t / image.height, r / image.width, b / image.height) for l, t, r, b in (f["box"] for f in found)]
            # The same size rule the exam's true things had to pass.
            theirs.append([s for s in shares if (s[2] - s[0]) * (s[3] - s[1]) >= MIN_SHARE and min(s[2] - s[0], s[3] - s[1]) >= MIN_SIDE])
            if count % 50 == 0:
                print(f"  Florence-2: {count}/{len(picks)}", flush=True)
        print(f"\nsame {len(picks)} photos for both:")
        show("our finder", tally([ours[n] for n in picks], [truths[n] for n in picks]))
        show("Florence-2", tally(theirs, [truths[n] for n in picks]))
        (args.model.parent / "exam_florence.json").write_text(json.dumps({"picks": picks.tolist(), "boxes": theirs}))


if __name__ == "__main__":
    main()
