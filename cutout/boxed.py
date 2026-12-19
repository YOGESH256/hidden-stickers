"""Training examples for the box-aware cut-out model, made from COCO.

    python -m cutout.boxed          # unpack COCO and build the examples, once

The model in train_mix.py answers "what stands out in this picture?". With two
people in one picture it keeps both. This file builds examples that teach a
different question: "here is a box; which pixels belong to the thing in it?"

COCO is a public set of everyday photos (streets, kitchens, groups of people)
in which every separate thing has its own outline and its own box. One
example is made per thing:

    picture     the part of the photo around the thing's box, with some room,
                squeezed to 128 x 128
    box layer   a 128 x 128 picture that is white inside the box and black
                outside it: this is how the model is told which thing we mean
    answer      white only where THAT thing is. A neighbour standing in the
                same picture is black, however much it stands out.

The same photo gives several examples with different boxes and different
answers, so the only way to get them right is to use the box.

Download first (see README): val2017.zip and annotations_trainval2017.zip
into data/downloads/coco/.
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import data

DOWNLOADS = data.DOWNLOADS / "coco"
COCO = data.ROOT / "data" / "coco"
OUTLINES = "annotations/instances_val2017.json"
SIZE = 128
EXAM_PHOTOS = 500  # photos set aside for the final exam, never trained on
MIN_SIDE = 48  # a thing's box must be at least this many pixels on its short side
MIN_SHARE = 0.015  # ... and cover at least this share of the photo
MIN_FILL = 0.15  # ... and the thing must fill at least this share of its own box
MAX_PER_PHOTO = 8  # the biggest few things of a crowded photo are enough
ROOM = 0.08  # room around the box when the model is used (same as pipeline/run.py)
ROOM_RANGE = (0.02, 0.25)  # while training the room varies, so box placement need not be exact

# Wobbly boxes. In real use the box comes from our finder, and its sides are off
# by about an eighth of the thing's size (measured on the exam photos: spread
# 0.124, no lean either way). A model that has only ever seen exact boxes
# follows a wrong box faithfully, and cuts off whatever the box missed. So each
# training thing is also shown with its box moved the way the finder moves it,
# while the right answer stays the whole thing. Segment Anything trains the same way.
WOBBLE = 0.125  # spread of each side's error, as a share of the thing's width or height
WOBBLE_MOST = 0.3  # no side is moved further than this
WOBBLE_COPIES = 3  # wobbly copies made of each training thing
WOBBLE_ROOM_RANGE = (0.05, 0.35)  # more room than before: a box that falls short must still leave the thing in view
WOBBLE_EXAM_ROOMS = (0.08, 0.15, 0.25)  # the exam is taken at each, to choose the room for real use

Box = tuple[int, int, int, int]


def frame_for(box: Box, width: int, height: int, room: tuple[float, float, float, float]) -> Box:
    """The part of the photo the model gets to see: the box grown by `room`
    (left, top, right, bottom, each as a share of the box's size), kept inside the photo."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    return (
        max(0, round(left - w * room[0])),
        max(0, round(top - h * room[1])),
        min(width, round(right + w * room[2])),
        min(height, round(bottom + h * room[3])),
    )


def box_layer(box: Box, frame: Box, size: int) -> np.ndarray:
    """size x size picture: 255 inside the box, 0 outside, as the box sits in the frame."""
    fw, fh = frame[2] - frame[0], frame[3] - frame[1]
    layer = Image.new("L", (size, size), 0)
    corners = (
        (box[0] - frame[0]) / fw * size,
        (box[1] - frame[1]) / fh * size,
        (box[2] - frame[0]) / fw * size - 1,
        (box[3] - frame[1]) / fh * size - 1,
    )
    ImageDraw.Draw(layer).rectangle(corners, fill=255)
    return np.asarray(layer)


def picture(photo: Image.Image, frame: Box, size: int) -> np.ndarray:
    """The frame cut from the photo and squeezed to size x size."""
    return np.asarray(photo.resize((size, size), Image.Resampling.BILINEAR, box=frame))


def extract() -> None:
    if not (COCO / OUTLINES).exists():
        print("unpacking the outlines file...")
        with zipfile.ZipFile(DOWNLOADS / "annotations_trainval2017.zip") as archive:
            archive.extract(OUTLINES, COCO)
    if not (COCO / "val2017").exists():
        print("unpacking 5,000 photos...")
        with zipfile.ZipFile(DOWNLOADS / "val2017.zip") as archive:
            for member in archive.namelist():
                # Only plain photo files from the expected folder are unpacked.
                if member.startswith("val2017/") and member.endswith(".jpg") and ".." not in member:
                    archive.extract(member, COCO)


def things() -> dict[str, list[dict]]:
    """For each split ("train", "exam"): the things worth making examples from.

    Each: {"file", "width", "height", "box", "shapes"} where shapes is a list
    of corner lists [x1, y1, x2, y2, ...] that together outline the thing.
    """
    with (COCO / OUTLINES).open() as f:
        listing = json.load(f)
    photos = {p["id"]: p for p in listing["images"]}
    per_photo: dict[int, list[dict]] = {}
    for note in listing["annotations"]:
        photo = photos[note["image_id"]]
        x, y, w, h = note["bbox"]
        # "iscrowd" marks a blob drawn round a whole crowd, not one thing.
        if note["iscrowd"] or not isinstance(note["segmentation"], list):
            continue
        if min(w, h) < MIN_SIDE or w * h < MIN_SHARE * photo["width"] * photo["height"] or note["area"] < MIN_FILL * w * h:
            continue
        shapes = [points for points in note["segmentation"] if len(points) >= 6]
        if not shapes:
            continue
        per_photo.setdefault(photo["id"], []).append(
            {
                "file": photo["file_name"],
                "width": photo["width"],
                "height": photo["height"],
                "box": (round(x), round(y), round(x + w), round(y + h)),
                "shapes": shapes,
                "area": note["area"],
            }
        )
    ids = sorted(per_photo)
    order = np.random.default_rng(0).permutation(len(ids))  # same split on every run
    exam_ids = {ids[i] for i in order[:EXAM_PHOTOS]}
    split: dict[str, list[dict]] = {"train": [], "exam": []}
    for photo_id in ids:
        biggest = sorted(per_photo[photo_id], key=lambda t: t["area"], reverse=True)[:MAX_PER_PHOTO]
        split["exam" if photo_id in exam_ids else "train"] += biggest
    return split


def answer_sheet(thing: dict) -> Image.Image:
    """Photo-sized picture: 255 where this one thing is, 0 elsewhere."""
    sheet = Image.new("L", (thing["width"], thing["height"]), 0)
    pen = ImageDraw.Draw(sheet)
    for points in thing["shapes"]:
        pen.polygon(list(zip(points[0::2], points[1::2])), fill=255)
    return sheet


def wobbly(box: Box, width: int, height: int, rng: np.random.Generator) -> Box:
    """The box as our finder might have drawn it: every side off by a little, in or out."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    for _ in range(20):
        dl, dt, dr, db = np.clip(rng.normal(0, WOBBLE, size=4), -WOBBLE_MOST, WOBBLE_MOST)
        new = (max(0, round(left + dl * w)), max(0, round(top + dt * h)), min(width, round(right + dr * w)), min(height, round(bottom + db * h)))
        if new[2] - new[0] >= 8 and new[3] - new[1] >= 8:
            return new
    return box


def prepare_wobble() -> None:
    """Wobbly-box examples: WOBBLE_COPIES of every training thing, and the exam things once per room."""
    listed = things()
    jobs = [("wobble_train", listed["train"], WOBBLE_COPIES, None)] + [(f"wobble_exam_{round(room * 100):02d}", listed["exam"], 1, room) for room in WOBBLE_EXAM_ROOMS]
    for split, items, copies, fixed_room in jobs:
        paths = cache_paths(split)
        outside_path = data.CACHE / f"boxed_{split}_outside.npy"
        if all(p.exists() for p in paths.values()) and outside_path.exists():
            print(f"{split}: already prepared")
            continue
        # The exam's boxes wobble the same way whatever the room, so the rooms can be compared.
        rng = np.random.default_rng(1 if fixed_room is None else 2)
        count = len(items) * copies
        photos = np.zeros((count, SIZE, SIZE, 3), dtype=np.uint8)
        boxes = np.zeros((count, SIZE, SIZE), dtype=np.uint8)
        strength = np.zeros((count, SIZE, SIZE), dtype=np.uint8)
        outside = np.zeros(count, dtype=np.float32)  # how much of the thing is not in view, counted in the view's pixels
        opened_name, opened = "", None
        for n, thing in enumerate(items):
            if thing["file"] != opened_name:
                with Image.open(COCO / "val2017" / thing["file"]) as im:
                    opened, opened_name = im.convert("RGB"), thing["file"]
            whole = answer_sheet(thing)
            total = float((np.asarray(whole) > 127).sum())
            for copy in range(copies):
                at = copy * len(items) + n  # copy 0 of every thing, then copy 1 of every thing, ...
                box = wobbly(thing["box"], thing["width"], thing["height"], rng)
                room = (fixed_room,) * 4 if fixed_room is not None else tuple(float(v) for v in rng.uniform(*WOBBLE_ROOM_RANGE, size=4))
                frame = frame_for(box, thing["width"], thing["height"], room)
                photos[at] = picture(opened, frame, SIZE)
                boxes[at] = box_layer(box, frame, SIZE)
                strength[at] = np.asarray(whole.resize((SIZE, SIZE), Image.Resampling.BILINEAR, box=frame))
                seen = float((np.asarray(whole.crop(frame)) > 127).sum())
                outside[at] = (total - seen) * SIZE * SIZE / max((frame[2] - frame[0]) * (frame[3] - frame[1]), 1)
            if (n + 1) % 2000 == 0:
                print(f"  {split}: {n + 1}/{len(items)}", flush=True)
        for part, array in (("photos", photos), ("boxes", boxes), ("strength", strength)):
            np.save(paths[part], array)
        np.save(outside_path, outside)
        print(f"{split}: {count} examples from {len(items)} things")


def cache_paths(split: str) -> dict[str, Path]:
    return {part: data.CACHE / f"boxed_{split}_{SIZE}_{part}.npy" for part in ("photos", "boxes", "strength")}


def prepare() -> None:
    extract()
    rng = np.random.default_rng(0)
    for split, listed in things().items():
        paths = cache_paths(split)
        if all(p.exists() for p in paths.values()):
            print(f"{split}: already prepared")
            continue
        data.CACHE.mkdir(parents=True, exist_ok=True)
        photos = np.zeros((len(listed), SIZE, SIZE, 3), dtype=np.uint8)
        boxes = np.zeros((len(listed), SIZE, SIZE), dtype=np.uint8)
        strength = np.zeros((len(listed), SIZE, SIZE), dtype=np.uint8)
        frames = []
        opened_name, opened = "", None
        for n, thing in enumerate(listed):
            if thing["file"] != opened_name:  # things of one photo are listed together
                with Image.open(COCO / "val2017" / thing["file"]) as im:
                    opened, opened_name = im.convert("RGB"), thing["file"]
            # Exam examples use the same fixed room as real use; training ones vary.
            a, b, c, d = (ROOM,) * 4 if split == "exam" else rng.uniform(*ROOM_RANGE, size=4)
            frame = frame_for(thing["box"], thing["width"], thing["height"], (float(a), float(b), float(c), float(d)))
            assert opened is not None
            photos[n] = picture(opened, frame, SIZE)
            boxes[n] = box_layer(thing["box"], frame, SIZE)
            strength[n] = np.asarray(answer_sheet(thing).resize((SIZE, SIZE), Image.Resampling.BILINEAR, box=frame))
            frames.append({"file": thing["file"], "box": thing["box"], "frame": frame})
            if (n + 1) % 2000 == 0:
                print(f"  {split}: {n + 1}/{len(listed)}", flush=True)
        for part, array in (("photos", photos), ("boxes", boxes), ("strength", strength)):
            np.save(paths[part], array)
        (data.CACHE / f"boxed_{split}_list.json").write_text(json.dumps(frames))
        print(f"{split}: {len(listed)} examples from {len({t['file'] for t in listed})} photos")


def load(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = cache_paths(split)
    return tuple(np.load(paths[part], mmap_mode="r") for part in ("photos", "boxes", "strength"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build box-aware training examples from COCO")
    parser.add_argument("--wobble", action="store_true", help="also build the examples with boxes moved the way our finder moves them")
    args = parser.parse_args()
    prepare()
    if args.wobble:
        prepare_wobble()


if __name__ == "__main__":
    main()
