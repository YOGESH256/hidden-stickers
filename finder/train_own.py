"""Teach our own finder from COCO (see finder/own.py for what it learns).

    python -m finder.train_own --prepare          # shrink the photos, once
    python -m finder.train_own --start-from runs/mix_128/best.pt

More photos, when the finder has memorised the ones it has:

    python -m finder.train_own --fetch 5000       # download 5,000 more COCO photos and shrink them
    python -m finder.train_own --carry-on runs/finder_224/best.pt --out runs/finder_224_more --epochs 30 --lr 5e-4

On a rented machine with an Nvidia card (colab/finder_train.ipynb): --half
does the sums in 16 bits, which is much faster there, and --resume carries on
from the last finished pass when the machine is taken away mid-run.

A second lesson, in seeing: --hint 1 also shows every picture to Florence-2 and
asks the finder to describe it the way Florence-2 does (finder/teach.py, Eyes).
The number is how hard that lesson may pull on the finder's eyes next to the
box lesson: 1 is "equally hard". The weight that gives that pull is measured
again every 50 steps, because both lessons' pulls change as training goes on
(RT-DETRv4 found that a fixed weight gives little and a pull-matched one much more,
and that comparing directions, cosine, beats comparing sizes).
--probe times a few steps and says how long the whole run would take.

A finder that sees a larger picture: --size 320. Small things are what the
finder misses most, and at 224 pixels they are only a few pixels wide. The
model's numbers stay the same in count (the file is no bigger); each look
takes about twice as long. The stored photos must be larger too, so prepare
them at the same size first:

    python -m finder.train_own --prepare --size 320
    python -m finder.train_own --size 320 --carry-on runs/finder_224_faces/best.pt --teacher --out runs/finder_320

Faces and other things COCO never boxes, learned from Florence-2 (round 3):

    python -m finder.teach train                  # save Florence-2's boxes for our first set of photos
    python -m finder.train_own --carry-on runs/finder_224_more/best.pt --teacher --out runs/finder_224_faces --epochs 20 --lr 3e-4

With --teacher the finder gets two more "centre" pictures to paint: one for
faces and one for other things. They are only marked right or wrong on
photos Florence-2 has looked at. On the other photos nobody has said where
the faces are, so the finder is not told off for seeing one there.

One training example is a photo and the list of boxes COCO's annotators drew
on it. From the boxes a target grid is made: a bright dot at each thing's
centre, and at that dot the thing's width, height and kind.

Only things big enough to become a sticker are used (at least 1% of the
photo). The finder is not asked to spot a fork on a far table.

The loss has three parts, as in CenterNet:
  centre   every cell: were you right about "a thing is centred here"?
           Cells right next to a true centre are forgiven for saying yes.
  size     only at true centres: how far off are width and height?
  kind     only at true centres: did you name the right kind?
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cutout import boxed, data
from cutout.model import count_parameters

from . import own

STORE = 256  # photos are kept at this size; a random part is cut out and shrunk to own.SIZE


def store_for(size: int) -> int:
    """The size photos are kept at for a finder that sees `size` pixels: a little larger,
    so that the random part cut out in training is still about as sharp as what the finder sees."""
    return STORE if size == own.SIZE else size * 6 // 5
MOST = 24  # boxes kept per photo (the biggest)
MIN_SHARE = 0.01  # a thing must cover at least this share of the photo
MIN_SIDE = 0.06  # ... and at least this share of the photo's width and of its height
HELD_BACK = 0.05
MORE_HELD = 250  # extra photos kept out of training once Florence-2 has boxed them, to check faces on


MORE = boxed.COCO / "train2017"  # extra photos fetched one by one from COCO's big training set
MORE_LIST = boxed.COCO / "more_list.json"


def things_in(notes: dict) -> tuple[dict[int, dict], dict[int, list[tuple]]]:
    """From a COCO outlines file: its photos, and for each photo the things big enough to matter."""
    kind_of = {c["id"]: n for n, c in enumerate(sorted(notes["categories"], key=lambda c: c["id"]))}
    photos = {p["id"]: p for p in notes["images"]}
    boxes: dict[int, list[tuple]] = {}
    for note in notes["annotations"]:
        photo = photos[note["image_id"]]
        x, y, w, h = note["bbox"]
        w, h = w / photo["width"], h / photo["height"]
        if note["iscrowd"] or w * h < MIN_SHARE or min(w, h) < MIN_SIDE:
            continue
        boxes.setdefault(photo["id"], []).append((x / photo["width"] + w / 2, y / photo["height"] + h / 2, w, h, kind_of[note["category_id"]]))
    return photos, boxes


# Kinds that make the stickers people want most: people and animals (numbers into own.KINDS).
LIVING = {0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}  # person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe


def download(names: list[str]) -> None:
    """Fetch these photos of COCO's big training set, one file each, skipping those already here."""
    import subprocess

    MORE.mkdir(parents=True, exist_ok=True)
    wanted = [name for name in names if not (MORE / name).exists()]
    if wanted:
        print(f"downloading {len(wanted)} photos...", flush=True)
        config = "\n".join(f'url = "http://images.cocodataset.org/train2017/{name}"\noutput = "{MORE / name}"' for name in wanted)
        subprocess.run(["curl", "--silent", "--fail", "--retry", "5", "--parallel", "--parallel-max", "16", "--config", "-"], input=config.encode(), check=False)


def fetch_listed(store: int = STORE) -> None:
    """On a fresh machine: download the extra photos the list already names, and shrink them."""
    listed = json.loads(MORE_LIST.read_text())
    download([item["file"] for item in listed])
    missing = [item["file"] for item in listed if not (MORE / item["file"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of the listed photos could not be downloaded (first: {missing[0]}): run this again")
    shrink("more", listed, MORE, store)


def fetch(count: int, seed: int = 0, living: bool = False, store: int = STORE) -> None:
    """Pick `count` photos from COCO's big training set, download them and shrink them.

    Only photos with two or more sticker-size things are picked: photos with
    several things in them are where the finder is weakest. With `living`,
    a photo with a sticker-size person or animal also qualifies. The boxes for
    these photos are in the outlines file we already have; only the photos
    themselves are downloaded, one file each.
    """
    with (boxed.COCO / "annotations" / "instances_train2017.json").open() as f:
        photos, boxes = things_in(json.load(f))
    busy = sorted(photo_id for photo_id, found in boxes.items() if len(found) >= 2 or (living and any(b[4] in LIVING for b in found)))
    already = {item["file"] for item in json.loads(MORE_LIST.read_text())} if MORE_LIST.exists() else set()
    fresh = [photo_id for photo_id in busy if photos[photo_id]["file_name"] not in already]
    picks = [fresh[i] for i in np.random.default_rng(seed).permutation(len(fresh))[:count]]
    print(f"{len(busy)} photos in the big set have 2 or more sticker-size things{' or a person or animal' if living else ''}; taking {len(picks)} new ones")
    names = [photos[photo_id]["file_name"] for photo_id in picks]
    download(names)
    listed = json.loads(MORE_LIST.read_text()) if MORE_LIST.exists() else []
    missing = 0
    for photo_id, name in zip(picks, names):
        try:
            with Image.open(MORE / name) as im:
                im.verify()
        except (OSError, SyntaxError):
            missing += 1  # failed or broken download: leave this photo out
            (MORE / name).unlink(missing_ok=True)
            continue
        listed.append({"file": name, "boxes": sorted(boxes[photo_id], key=lambda b: b[2] * b[3], reverse=True)[:MOST]})
    MORE_LIST.write_text(json.dumps(listed))
    print(f"downloaded {len(names) - missing} photos ({missing} failed); {len(listed)} extra photos in all")
    fetch_listed(store)  # on a fresh machine the photos listed earlier are not here yet either


def shrink(split: str, listed: list[dict], folder: Path, store: int = STORE) -> None:
    """Save photos at store x store pixels with their boxes, as two arrays."""
    photo_path, box_path = paths(split, store)
    photos = np.zeros((len(listed), store, store, 3), dtype=np.uint8)
    boxes = np.full((len(listed), MOST, 5), -1, dtype=np.float32)  # -1 marks "no box in this slot"
    for n, item in enumerate(listed):
        with Image.open(folder / item["file"]) as im:
            photos[n] = np.asarray(im.convert("RGB").resize((store, store), Image.Resampling.BILINEAR))
        boxes[n, : len(item["boxes"])] = item["boxes"]
    np.save(photo_path, photos)
    np.save(box_path, boxes)
    count = int((boxes[..., 4] >= 0).sum())
    print(f"{split}: {len(listed)} photos, {count} things ({count / len(listed):.1f} per photo)")


def listing() -> dict[str, list[dict]]:
    """For "train" and "exam": [{"file", "boxes": [(cx, cy, w, h, kind), ...]}], boxes as shares of the photo.

    The exam photos are the same 500 that cutout/boxed.py set aside.
    """
    with (boxed.COCO / boxed.OUTLINES).open() as f:
        photos, boxes = things_in(json.load(f))
    exam_files = {item["file"] for item in json.loads((data.CACHE / "boxed_exam_list.json").read_text())}
    split: dict[str, list[dict]] = {"train": [], "exam": []}
    for photo_id in sorted(boxes):
        biggest = sorted(boxes[photo_id], key=lambda b: b[2] * b[3], reverse=True)[:MOST]
        name = photos[photo_id]["file_name"]
        split["exam" if name in exam_files else "train"].append({"file": name, "boxes": biggest})
    return split


def paths(split: str, store: int = STORE) -> tuple[Path, Path]:
    """The photos (one file per stored size) and their boxes (the same whatever the size: they are shares of the photo)."""
    return data.CACHE / f"finder_{split}_{store}_photos.npy", data.CACHE / f"finder_{split}_boxes.npy"


def prepare(store: int = STORE) -> None:
    for split, listed in listing().items():
        shrink(split, listed, boxed.COCO / "val2017", store)


def load(split: str, store: int = STORE) -> tuple[np.ndarray, np.ndarray]:
    photo_path, box_path = paths(split, store)
    if not photo_path.exists():
        raise SystemExit(f"{photo_path.name} is not there yet: run  python -m finder.train_own --prepare --size <the finder's size>")
    return np.load(photo_path, mmap_mode="r"), np.load(box_path)


def vary(photos: np.ndarray, boxes: np.ndarray, rng: np.random.Generator, dev: torch.device | None = None, size: int = own.SIZE) -> tuple[torch.Tensor, np.ndarray]:
    """Free extra variety for one batch: cut out a random part of each photo, mirror half of them.

    The boxes are moved to match. A thing whose centre falls outside the cut
    is dropped; one that is cut through is clipped to what is still visible.
    Returns the pictures (ready for the model, on the processor) and the boxes.
    With `dev` the shrinking is done on that graphics card and the pictures stay there:
    a rented machine has few processor cores, and they would hold the card up.
    """
    pictures, boxes = [], boxes.copy()
    store = photos.shape[1]  # the size the photos are kept at
    for n in range(len(photos)):
        w, h = rng.uniform(0.65, 1.0, size=2)
        left, top = rng.uniform(0, 1 - w), rng.uniform(0, 1 - h)
        flip = rng.random() < 0.5
        x0, y0, x1, y1 = round(left * store), round(top * store), round((left + w) * store), round((top + h) * store)
        part = torch.from_numpy(np.ascontiguousarray(photos[n, y0:y1, x0:x1]))
        part = (part.to(dev) if dev is not None else part).permute(2, 0, 1)[None].float()
        part = F.interpolate(part, size=(size, size), mode="bilinear", align_corners=False)
        pictures.append(part.flip(-1) if flip else part)
        b = boxes[n]
        l, r = (b[:, 0] - b[:, 2] / 2 - left) / w, (b[:, 0] + b[:, 2] / 2 - left) / w
        t, bottom = (b[:, 1] - b[:, 3] / 2 - top) / h, (b[:, 1] + b[:, 3] / 2 - top) / h
        cx, cy = (l + r) / 2, (t + bottom) / 2
        l, r, t, bottom = l.clip(0, 1), r.clip(0, 1), t.clip(0, 1), bottom.clip(0, 1)
        smallest = np.where(b[:, 4] >= own.COCO, MIN_SIDE / 2, MIN_SIDE)  # faces and other things may be smaller
        keep = (b[:, 4] >= 0) & (cx > 0) & (cx < 1) & (cy > 0) & (cy < 1) & (r - l > smallest) & (bottom - t > smallest)
        new_cx = (l + r) / 2
        b[:, 0] = 1 - new_cx if flip else new_cx
        b[:, 1], b[:, 2], b[:, 3] = (t + bottom) / 2, r - l, bottom - t
        b[~keep, 4] = -1
    x = torch.cat(pictures)
    return ((x / 255 - 0.5) / 0.25), boxes  # same scaling as cutout.data.to_model_input


def targets(boxes: np.ndarray, grid: int = own.GRID) -> tuple[torch.Tensor, torch.Tensor]:
    """Boxes -> (bright-dot grids, list of true centres).

    Three grids per photo: COCO's kinds, faces, other things. A grid is 1.0
    at each thing's centre cell and fades around it, more slowly for bigger
    things: nearly-right cells are punished less.
    """
    ys, xs = np.mgrid[0:grid, 0:grid]
    heat = np.zeros((len(boxes), 3, grid, grid), dtype=np.float32)
    centres = []  # (photo number, cell y, cell x, width, height, kind)
    for n in range(len(boxes)):
        for cx, cy, w, h, kind in boxes[n][boxes[n][:, 4] >= 0].tolist():
            x, y = min(grid - 1, int(cx * grid)), min(grid - 1, int(cy * grid))
            spread = max(0.8, min(w, h) * grid / 6)
            which = 0 if kind < own.COCO else 1 + int(kind) - own.COCO
            heat[n, which] = np.maximum(heat[n, which], np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * spread**2)))
            heat[n, which, y, x] = 1.0
            centres.append((n, y, x, w, h, int(kind)))
    return torch.from_numpy(heat), torch.tensor(centres, dtype=torch.float32).reshape(-1, 6)


def centre_loss(scores: torch.Tensor, heat: torch.Tensor) -> torch.Tensor:
    """How wrong one "is a thing centred here?" picture is, summed over its cells (focal loss)."""
    sure = scores.sigmoid().clamp(1e-4, 1 - 1e-4)
    at_centre = heat == 1
    hit = -((1 - sure) ** 2 * sure.log())[at_centre].sum()
    miss = -((1 - heat) ** 4 * sure**2 * (1 - sure).log())[~at_centre].sum()
    return hit + miss


def loss_fn(answer: torch.Tensor, heat: torch.Tensor, centres: torch.Tensor, taught: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """`taught` says, per photo, whether Florence-2's boxes are known for it."""
    coco = centres[centres[:, 5] < own.COCO] if len(centres) else centres
    centre = centre_loss(answer[:, 0], heat[:, 0]) / max(1, len(coco))
    extra = answer.sum() * 0
    if answer.shape[1] >= own.OUTPUTS_EXTRA and taught.any():
        # Faces and other things: only on photos where we know where they are.
        n_extra = max(1, len(centres) - len(coco))
        extra = centre_loss(answer[taught, own.OUTPUTS :], heat[taught, 1:]) / n_extra
    if len(centres):
        n, y, x = centres[:, 0].long(), centres[:, 1].long(), centres[:, 2].long()
        size = F.l1_loss(answer[n, 1:3, y, x].sigmoid(), centres[:, 3:5])
    else:
        size = answer.sum() * 0
    if len(coco):
        n, y, x = coco[:, 0].long(), coco[:, 1].long(), coco[:, 2].long()
        kind = F.cross_entropy(answer[n, 3 : 3 + own.COCO, y, x], coco[:, 5].long())
    else:
        kind = answer.sum() * 0
    total = centre + extra + 5 * size + 0.5 * kind
    return total, {"centre": centre.item(), "extra": extra.item(), "size": size.item(), "kind": kind.item()}


def overlap(a: tuple, b: tuple) -> float:
    shared = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    together = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / together if together > 0 else 0.0


@torch.no_grad()
def score(model, photos: np.ndarray, boxes: np.ndarray, picks: np.ndarray, dev: torch.device) -> dict[str, float]:
    """How well things are found, counting a box as right when it overlaps a true box by half or more.

    found      share of true things that got a right box
    right      share of the model's boxes that are right
    per photo  how many boxes it proposes per photo
    The same again for faces alone ("faces found", "faces right") where the
    true boxes include Florence-2's.
    """
    model.eval()
    counts = {group: {"things": 0, "found": 0, "proposed": 0, "right": 0} for group in ("coco", "face", "thing")}
    group_of = lambda kind: "coco" if kind < own.COCO else "face" if kind == own.FACE else "thing"
    for start in range(0, len(picks), 32):
        ids = np.sort(picks[start : start + 32])
        x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[ids])).to(dev))
        x = F.interpolate(x, size=(model.size, model.size), mode="bilinear", align_corners=False)
        for guesses, truth in zip(own.read_boxes(model(x)), boxes[ids]):
            for group, tally in counts.items():
                true_boxes = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in truth if kind >= 0 and group_of(kind) == group]
                guess_boxes = [g["box"] for g in guesses if group_of(g["kind"]) == group]
                tally["things"] += len(true_boxes)
                tally["proposed"] += len(guess_boxes)
                tally["found"] += sum(any(overlap(t, g) >= 0.5 for g in guess_boxes) for t in true_boxes)
                tally["right"] += sum(any(overlap(t, g) >= 0.5 for t in true_boxes) for g in guess_boxes)
    out = {"found": counts["coco"]["found"] / max(counts["coco"]["things"], 1), "right": counts["coco"]["right"] / max(counts["coco"]["proposed"], 1),
           "per photo": counts["coco"]["proposed"] / max(len(picks), 1)}
    for group in ("face", "thing"):
        out[f"{group}s"] = counts[group]["things"]
        out[f"{group}s found"] = counts[group]["found"] / max(counts[group]["things"], 1)
        out[f"{group}s right"] = counts[group]["right"] / max(counts[group]["proposed"], 1)
        out[f"{group}s per photo"] = counts[group]["proposed"] / max(len(picks), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train our own finder")
    parser.add_argument("--prepare", action="store_true", help="shrink the COCO photos and stop")
    parser.add_argument("--fetch", type=int, default=0, help="download this many more COCO photos, shrink them and stop")
    parser.add_argument("--living", action="store_true", help="with --fetch: also take photos with a sticker-size person or animal, not only busy ones")
    parser.add_argument("--fetch-listed", action="store_true", help="on a fresh machine: download the extra photos already in the list, shrink them and stop")
    parser.add_argument("--half", action="store_true", help="16-bit sums on an Nvidia card: much faster there (no effect elsewhere)")
    parser.add_argument("--resume", action="store_true", help="carry on from --out's last finished pass, if there is one")
    parser.add_argument("--hint", type=float, default=0.0, help="lesson in seeing from Florence-2: how hard it pulls on the finder's eyes next to the box lesson (1: equally; 0: no such lesson)")
    parser.add_argument("--probe", action="store_true", help="time a few steps, say how long the whole run would take, and stop")
    parser.add_argument("--carry-on", type=Path, default=None, help="one of our finders, to keep training it")
    parser.add_argument("--teacher", action="store_true", help="also learn faces and other things from Florence-2's boxes (finder/teach.py)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-from", type=Path, default=None, help="one of our cut-out models, to borrow what it has learned")
    parser.add_argument("--limit", type=int, default=None, help="use only this many photos (quick trial)")
    parser.add_argument("--backbone", choices=("efficientnet",), default=None, help="a test: borrow the finder's eyes from a model trained on ImageNet (finder/borrowed.py)")
    parser.add_argument("--fresh-eyes", action="store_true", help="with --backbone: the same shape of model, but starting from nothing")
    parser.add_argument("--size", type=int, default=own.SIZE, help="the picture size the finder sees (a multiple of 16). With --prepare, --fetch and --fetch-listed: store the photos for that size")
    parser.add_argument("--out", type=Path, default=data.ROOT / "runs" / "finder_224")  # never own.DEFAULT's folder: that is the finder in use
    args = parser.parse_args()
    if args.size % 16:
        raise SystemExit("--size must be a multiple of 16: the model halves the picture four times")
    if args.backbone and (args.hint or args.start_from or args.carry_on):
        raise SystemExit("--backbone starts a new kind of finder: it cannot be combined with --hint, --start-from or --carry-on")
    if args.hint and args.size != own.SIZE:
        raise SystemExit(f"--hint only works at {own.SIZE} pixels: Florence-2's grid would not line up with the finder's at another size")
    store, grid = store_for(args.size), args.size // own.STRIDE
    if args.prepare:
        prepare(store)
        return
    if args.fetch_listed:
        fetch_listed(store)
        return
    if args.fetch:
        fetch(args.fetch, args.seed, args.living, store)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = data.device()
    photos, boxes = load("train", store)
    order = np.random.default_rng(args.seed).permutation(len(photos))
    n_held = max(1, int(len(order) * HELD_BACK))
    held, train = order[:n_held], order[n_held:]  # the held-back photos stay the same when more are added
    face_held = held  # photos that faces are checked on; some of the extra photos join below
    taught = np.zeros(len(photos), dtype=bool)  # per photo: do we have Florence-2's boxes for it?
    if args.teacher:
        from . import teach

        lessons = teach.lessons("train")
        boxes = np.concatenate([boxes, lessons], axis=1)  # more box slots per photo: COCO's, then Florence-2's
        # Only photos Florence-2 has looked at: on the others, "no face box" does not mean "no face".
        taught = teach.boxed_by_teacher("train")
        kinds = lessons[..., 4]
        print(f"Florence-2's lessons for {len(photos)} photos: {int((kinds == own.FACE).sum())} faces, {int((kinds == own.THING).sum())} other things")
    if paths("more", store)[0].exists():
        more_photos, more_boxes = load("more", store)
        more_taught = np.zeros(len(more_photos), dtype=bool)
        if args.teacher and (boxed.COCO / "teacher_more.json").exists():
            lessons = teach.lessons("more")
            if len(lessons) != len(more_boxes):
                raise SystemExit(f"the list of extra photos has {len(lessons)} entries but {len(more_boxes)} are stored: run --fetch again to finish it")
            more_taught = teach.boxed_by_teacher("more")
            more_boxes = np.concatenate([more_boxes, lessons], axis=1)
            kinds = lessons[..., 4]
            print(f"Florence-2's lessons for {len(more_photos)} extra photos: {int((kinds == own.FACE).sum())} faces, {int((kinds == own.THING).sum())} other things")
        elif args.teacher:  # no lessons for these photos: empty slots
            more_boxes = np.concatenate([more_boxes, np.full((len(more_boxes), boxes.shape[1] - more_boxes.shape[1], 5), -1, dtype=np.float32)], axis=1)
        more_ids = len(photos) + np.arange(len(more_photos))
        if more_taught.any():
            # Keep a few of the extra photos out of training, so there are more faces to check against.
            # The first ones in the list that Florence-2 has boxed: --fetch only ever adds to the end,
            # so these stay the same photos however many are fetched later. At most a tenth.
            keep_out = more_ids[more_taught][: min(MORE_HELD, int(more_taught.sum()) // 10)]
            face_held, more_ids = np.concatenate([held, keep_out]), np.setdiff1d(more_ids, keep_out)
        train = np.concatenate([train, more_ids])
        photos, boxes = np.concatenate([photos, more_photos]), np.concatenate([boxes, more_boxes])
        taught = np.concatenate([taught, more_taught])
        print(f"using {len(more_photos)} extra photos")
    if args.limit:
        train = rng.permutation(train)[: args.limit]

    outputs = own.OUTPUTS_EXTRA if args.teacher else own.OUTPUTS
    if args.backbone:
        from . import borrowed

        model = borrowed.Finder(outputs=outputs, size=args.size, pretrained=not args.fresh_eyes)
        print(f"eyes: {borrowed.NAME}, {'starting from nothing' if args.fresh_eyes else 'as trained on ImageNet'}")
    else:
        model = own.Finder(outputs=outputs, size=args.size)
    if args.start_from:
        # The finder's U-Net part has the same layers as the cut-out model, so
        # all of that model's numbers fit. Only the finder's own last layer starts fresh.
        saved = torch.load(args.start_from, map_location="cpu", weights_only=True)["model"]
        model.net.load_state_dict(saved)
        print(f"borrowed the cut-out model's layers from {args.start_from}")
    if args.carry_on:
        saved = torch.load(args.carry_on, map_location="cpu", weights_only=True)["model"]
        had = saved["head.weight"].shape[0]
        if had < model.head.out_channels:
            # The saved finder has no face and other-thing pictures yet. Keep
            # everything it knows; the two new pictures start out saying "nothing here".
            weight, bias = model.head.weight.detach().clone(), model.head.bias.detach().clone()
            weight[:had], bias[:had] = saved["head.weight"], saved["head.bias"]
            weight[had:] *= 0.1
            bias[had:] = -2.2
            saved = {**saved, "head.weight": weight, "head.bias": bias}
        model.load_state_dict(saved)
        print(f"carrying on from {args.carry_on}")
    else:
        # A fresh finder starts out saying "no thing here" almost everywhere, which is nearly always true.
        torch.nn.init.constant_(model.head.bias[0], -2.2)
        if args.teacher:
            torch.nn.init.constant_(model.head.bias[own.OUTPUTS :], -2.2)
    model.to(dev)
    eyes = adapter = None
    learners = list(model.parameters())
    if args.hint:
        from . import teach

        eyes = teach.Eyes(dev)
        # Translates the finder's 512 numbers per square into Florence-2's 768. A training aid: it is not part of the finder.
        # Two layers, the first looking at each square's neighbours: the two models are built differently,
        # and a plain one-to-one translation between them is known to pass on little.
        wide = model.net.down[-1][-3].out_channels
        adapter = torch.nn.Sequential(torch.nn.Conv2d(wide, wide, 3, padding=1), torch.nn.ReLU(inplace=True), torch.nn.Conv2d(wide, eyes.NUMBERS, 1)).to(dev)
        learners += list(adapter.parameters())
    hint_weight = 0.0  # set from the two lessons' pulls at the first step
    eye_layer = model.net.down[-1][-3].weight if args.hint else None  # the last layer both lessons pass through: their pulls are compared here
    optimiser = torch.optim.Adam(learners, lr=args.lr)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1)
    print(
        f"device {dev} | {count_parameters(model) / 1e6:.2f}M parameters | {len(train)} photos to learn from, {n_held} held back | "
        f"{args.size} px, {grid} x {grid} grid | {steps_per_epoch} steps per pass",
        flush=True,
    )

    half = args.half and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    on_card = dev if dev.type == "cuda" else None  # where vary() shrinks the pictures
    log_path = args.out / "log.csv"
    best, first = -1.0, 1
    last = args.out / "last.pt"
    kept = torch.load(last, map_location="cpu", weights_only=False) if args.resume and last.exists() and not args.probe else {}
    plan = [args.epochs, steps_per_epoch, args.batch, args.lr] + ([args.hint] if args.hint else []) + ([f"{args.size} px"] if args.size != own.SIZE else [])
    plan += [f"{args.backbone}{' fresh' if args.fresh_eyes else ''}"] if args.backbone else []
    if "optimiser" in kept:
        if kept["plan"] != plan:
            raise SystemExit(f"{last} was made with other settings (passes, photos, batch, lr): {kept['plan']}. Use the same ones, or another --out.")
        model.load_state_dict(kept["model"])
        if adapter is not None:
            adapter.load_state_dict(kept["adapter"])
            hint_weight = kept["hint_weight"]
        optimiser.load_state_dict(kept["optimiser"])
        schedule.load_state_dict(kept["schedule"])
        scaler.load_state_dict(kept["scaler"])
        rng.bit_generator.state = kept["rng"]
        best, first = kept["best"], kept["epoch"] + 1
        print(f"resuming after pass {kept['epoch']} of {args.epochs}", flush=True)
    elif not args.probe:
        with log_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(["epoch", "loss", "found", "right", "per_photo", "seconds"])
    for epoch in range(first, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        shuffled = train[rng.permutation(len(train))]
        sums = {"total": 0.0, "centre": 0.0, "extra": 0.0, "size": 0.0, "kind": 0.0, "hint": 0.0}
        for step in range(steps_per_epoch):
            ids = np.sort(shuffled[step * args.batch : (step + 1) * args.batch])
            x, b = vary(photos[ids], boxes[ids], rng, on_card, args.size)
            heat, centres = targets(b, grid)
            optimiser.zero_grad(set_to_none=True)
            x = x.to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                answer, bottom = model(x, deep=True)
                seen = adapter(bottom) if adapter is not None else None
            # The marking is done in 32 bits: in 16 bits "almost certain" rounds to "certain" and its log is infinite.
            loss, parts = loss_fn(answer.float(), heat.to(dev), centres.to(dev), torch.from_numpy(taught[ids]).to(dev))
            if eyes is not None:
                # 0 when every square is described in the same direction as Florence-2 describes it, 1 when unrelated.
                hint = 1 - F.cosine_similarity(seen.float(), eyes.describe(x), dim=1).mean()
                if step % 50 == 0 or hint_weight == 0.0:
                    pull_box = torch.autograd.grad(scaler.scale(loss), eye_layer, retain_graph=True)[0].float().norm().item()
                    pull_seeing = torch.autograd.grad(scaler.scale(hint), eye_layer, retain_graph=True)[0].float().norm().item()
                    if pull_seeing > 0 and math.isfinite(pull_box) and math.isfinite(pull_seeing):
                        wanted = min(max(args.hint * pull_box / pull_seeing, 1e-3), 1e5)
                        hint_weight = wanted if hint_weight == 0.0 else 0.9 * hint_weight + 0.1 * wanted
                loss = loss + hint_weight * hint
                parts["hint"] = hint.item()
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            sums["total"] += loss.item()
            for key, value in parts.items():
                sums[key] += value
            if args.probe:
                # Time 30 steps after 5 to warm up (fewer when a pass is shorter than that), then stop: nothing is saved.
                at = (epoch - first) * steps_per_epoch + step
                if at in (5, 35) or at == args.epochs * steps_per_epoch - 1:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    if at == 5:
                        probe_started = time.perf_counter()
                    else:
                        per_step = (time.perf_counter() - probe_started) / (at - 5)
                        hours = per_step * steps_per_epoch * args.epochs / 3600
                        print(f"probe: {args.batch / per_step:.0f} photos a second; {args.epochs} passes would take about {hours:.1f} hours of training", flush=True)
                        return
            if (step + 1) % 100 == 0:
                done = (step + 1) / steps_per_epoch
                spent = time.perf_counter() - started
                print(f"  pass {epoch}: {done:.0%} done, {spent / done * (1 - done) / 60:.0f} min left in this pass", flush=True)

        if args.probe:
            continue  # a probe only times the steps: no marking, nothing saved
        val = score(model, photos, boxes, held, dev)
        if len(face_held) > len(held):
            # COCO's kinds are still checked on the first held-back photos only: an
            # earlier round already learned COCO's boxes for the extra photos.
            wider = score(model, photos, boxes, face_held, dev)
            val.update({key: value for key, value in wider.items() if key.startswith(("face", "thing"))})
        seconds = time.perf_counter() - started
        means = {k: v / steps_per_epoch for k, v in sums.items()}
        # One number to pick the best pass by: both finding things and not inventing them matter.
        both = 2 * val["found"] * val["right"] / max(val["found"] + val["right"], 1e-9)
        faces = ""
        if args.teacher:
            # Faces count too when picking the best pass.
            face_both = 2 * val["faces found"] * val["faces right"] / max(val["faces found"] + val["faces right"], 1e-9)
            both = (both + face_both) / 2
            faces = (f"  | faces: found {val['faces found']:.0%} of {val['faces']}, {val['faces right']:.0%} right"
                     f"  | other things: found {val['things found']:.0%} of {val['things']}, {val['things right']:.0%} right")
        state = {"model": model.state_dict(), "size": args.size, "epoch": epoch, "val": both}
        if args.backbone:
            state["backbone"] = args.backbone
        marker = ""
        if both > best:
            best = both
            torch.save(state, args.out / "best.pt")
            marker = "  saved"
        # last.pt also holds what --resume needs to carry on exactly where this pass ended.
        resume = {"optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(), "scaler": scaler.state_dict(),
                  "rng": rng.bit_generator.state, "best": best, "plan": plan}
        if adapter is not None:
            resume["adapter"], resume["hint_weight"] = adapter.state_dict(), hint_weight
        torch.save({**state, **resume}, args.out / "last.tmp")
        (args.out / "last.tmp").replace(last)  # written whole or not at all: a machine taken away mid-save leaves the old one
        print(
            f"epoch {epoch:>2}/{args.epochs}  loss {means['total']:.3f} (centre {means['centre']:.2f}, size {means['size']:.3f}, kind {means['kind']:.2f}"
            f"{', seeing ' + format(means['hint'], '.3f') + ' at weight ' + format(hint_weight, '.0f') if args.hint else ''})  "
            f"found {val['found']:.0%} of things, {val['right']:.0%} of its boxes right, {val['per photo']:.1f} boxes per photo{faces}  "
            f"{seconds / 60:.1f} min{marker}",
            flush=True,
        )
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{means['total']:.4f}", f"{val['found']:.4f}", f"{val['right']:.4f}", f"{val['per photo']:.2f}", f"{seconds:.1f}"])
    if not args.probe:
        print(f"best pass saved -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
