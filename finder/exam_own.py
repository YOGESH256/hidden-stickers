"""Final exam for our own finder, next to Florence-2.

    python -m finder.exam_own
    python -m finder.exam_own --florence 150      # also run Florence-2 on 150 of the photos
    python -m finder.exam_own --real              # also the way the app finds: from the full photo, with zoomed-in pieces
    python -m finder.exam_own --seen              # also 500 photos the finder was trained on: has it learned its own lessons?

Uses the 500 COCO photos set aside and never trained on. A box counts as
right when it overlaps a true box by half or more.

    found   of the true things, the share that got a right box
    right   of the boxes the finder drew, the share that are right

"found" is also split by how much of the photo a thing covers, because for
stickers the big, main things matter most.

Two finders are best compared on "the 5 surest boxes a photo". How sure a
finder says it is differs from one finder to the next, so at a fixed pass
mark a careful finder looks worse than it is and a bold one better.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cutout import boxed, data

from . import own
from .train_own import HELD_BACK, MIN_SHARE, MIN_SIDE, listing, load, overlap, store_for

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
    parser.add_argument("--seen", action="store_true", help="also score it on 500 photos it was trained on. Far above the exam: it is learning those photos by heart. The same as the exam and low: it has not learned its lessons yet")
    parser.add_argument("--real", action="store_true", help="also score the finder the way the app uses it: on the full-size photos, with and without zoomed-in pieces")
    args = parser.parse_args()

    dev = data.device()
    model = own.load(args.model, dev)
    photos, boxes = load("exam", store_for(model.size))
    truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in photo if kind >= 0] for photo in boxes]
    ours, surest, extra = [], [], 0
    with torch.no_grad():
        for start in range(0, len(photos), 32):
            x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[start : start + 32])).to(dev))
            x = F.interpolate(x, size=(model.size, model.size), mode="bilinear", align_corners=False)
            for found in own.read_boxes(model(x), pass_mark=0.02):  # surest first
                # COCO has no boxes for faces or "other things", so those guesses
                # cannot be marked right or wrong here: they are counted apart.
                ours.append([g["box"] for g in found if g["kind"] < own.COCO and g["sure"] > own.PASS_MARK])
                surest.append([g["box"] for g in found if g["kind"] < own.COCO][:5])
                extra += sum(g["kind"] >= own.COCO and g["sure"] > own.PASS_MARK for g in found)
    print(f"{len(photos)} exam photos, {sum(len(t) for t in truths)} true things | the finder sees {model.size} px")
    if extra:
        print(f"(plus {extra / len(photos):.1f} face and other-thing boxes per photo, which this exam cannot mark)")
    show("our finder", tally(ours, truths))
    show("its 5 surest boxes a photo (the fair way to compare two finders)", tally(surest, truths))

    if args.seen:
        seen_photos, seen_boxes = load("train", store_for(model.size))
        order = np.random.default_rng(0).permutation(len(seen_photos))  # the same split as in training
        picks = np.sort(order[max(1, int(len(order) * HELD_BACK)) :][:500])
        seen_truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in seen_boxes[n] if kind >= 0] for n in picks]
        seen_surest = []
        with torch.no_grad():
            for start in range(0, len(picks), 32):
                x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(seen_photos[picks[start : start + 32]])).to(dev))
                x = F.interpolate(x, size=(model.size, model.size), mode="bilinear", align_corners=False)
                seen_surest += [[g["box"] for g in found if g["kind"] < own.COCO][:5] for found in own.read_boxes(model(x), pass_mark=0.02)]
        show("on 500 photos it was TRAINED on, its 5 surest boxes a photo", tally(seen_surest, seen_truths))

    if args.real:
        # The same photos at full size through own.find, as the chain and the app call it.
        # "generous" is what the app does: a lower pass mark, and four zoomed-in pieces as well as the whole photo.
        files = [item["file"] for item in listing()["exam"]]
        for name, how in (("one look", {}), ("with zoomed-in pieces", {"pieces": True}), ("generous, as the app", {"pass_mark": own.GENEROUS_MARK, "pieces": True})):
            guesses, spent = [], 0.0
            for file in files:
                with Image.open(boxed.COCO / "val2017" / file) as opened:
                    image = opened.convert("RGB")
                started = time.perf_counter()
                found = own.find(model, image, dev, **how)
                spent += time.perf_counter() - started
                shares = [(f["box"][0] / image.width, f["box"][1] / image.height, f["box"][2] / image.width, f["box"][3] / image.height) for f in found if f["label"] not in ("face", "thing")]
                guesses.append([s for s in shares if (s[2] - s[0]) * (s[3] - s[1]) >= MIN_SHARE and min(s[2] - s[0], s[3] - s[1]) >= MIN_SIDE])
            show(f"full photos, {name} ({spent / len(files) * 1000:.0f} ms a photo)", tally(guesses, truths))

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
