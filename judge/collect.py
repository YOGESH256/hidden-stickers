"""Make a pile of sticker candidates for a person to mark good or bad.

    python -m judge.collect

Runs steps 1 to 4 of the chain (find, filter, crop, cut out) over photos the
cut-out model never trained on, and saves every candidate sticker, good or
bad, into data/judge/items/. Run `python -m judge.label` next.

Photos come from the three datasets already on disk: objects (the DUTS photos
held back during training), pets (the test set) and people (P3M-500-P).
Safe to stop and run again: photos already done are skipped.

    python -m judge.collect --generous --coco 150
    python -m judge.collect --generous --folder ~/Pictures/for_stickers

--generous finds with our own finder at its generous setting (many more
boxes, much more junk): candidates for teaching the judge to sort them.
--coco takes everyday photos from the 500 COCO photos no model trained on;
--folder takes your own photos. With either, the three datasets above are
left out unless asked for by number.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from cutout import data, mix
from cutout.train_mix import HELD_BACK
from pipeline.run import CUTTER, LONGEST, candidates, load_models
from sticker.make import to_webp

FOLDER = data.ROOT / "data" / "judge"
ITEMS = FOLDER / "items"
LIST = FOLDER / "items.csv"  # one row per candidate: id, dataset, photo, label
MORE = FOLDER / "items_more.csv"  # for candidates from generous finding: id, how sure the finder was, box, photo size
PHOTO_KINDS = (".jpg", ".jpeg", ".png", ".webp")  # not .heic: iPhone photos must be exported as JPEG first


def photos_to_use(counts: dict[str, int], seed: int) -> list[tuple[str, str]]:
    """(dataset, photo file) pairs, mixed so every dataset shows up early."""
    rng = np.random.default_rng(seed)
    chosen = []
    for source, count in counts.items():
        if source == "duts":
            # Same rule as train_mix.py: these were held back, never trained on.
            files = [p for p, _ in mix.pairs("duts", "train")]
            held = np.random.default_rng(0).permutation(len(files))[: max(1, int(len(files) * HELD_BACK))]
            files = [files[i] for i in held]
        elif source == "coco":
            # The 500 COCO photos set aside in cutout/boxed.py: neither the cutter nor the finder trained on them.
            import json

            from cutout import boxed

            # The list has one row per boxed thing: take each photo once.
            files = [boxed.COCO / "val2017" / name for name in sorted({item["file"] for item in json.loads((data.CACHE / "boxed_exam_list.json").read_text())})]
        else:
            files = [p for p, _ in mix.pairs(source, "exam")]
        picks = rng.choice(len(files), min(count, len(files)), replace=False)
        chosen += [(source, str(files[i])) for i in picks]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Make sticker candidates to label")
    parser.add_argument("--objects", type=int, default=None, help="default 120")
    parser.add_argument("--pets", type=int, default=None, help="default 60")
    parser.add_argument("--people", type=int, default=None, help="default 40")
    parser.add_argument("--coco", type=int, default=0, help="this many everyday photos from COCO's held-back 500")
    parser.add_argument("--folder", type=Path, default=None, help="a folder of your own photos: all are used")
    parser.add_argument("--generous", action="store_true", help="find with our own finder, generous setting")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    usual = {"objects": 0, "pets": 0, "people": 0} if args.coco or args.folder else {"objects": 120, "pets": 60, "people": 40}
    counts = {"duts": usual["objects"] if args.objects is None else args.objects, "pets": usual["pets"] if args.pets is None else args.pets,
              "p3m": usual["people"] if args.people is None else args.people, "coco": args.coco}

    ITEMS.mkdir(parents=True, exist_ok=True)
    done = set()
    if LIST.exists():
        with LIST.open() as f:
            done = {row["photo"] for row in csv.DictReader(f)}
    else:
        LIST.write_text("id,dataset,photo,label\n")

    models = load_models(CUTTER, judge=None, captions=False)
    if args.generous:
        from finder import own

        models.own_finder, models.generous = own.load(own.DEFAULT, models.dev), True
        if not MORE.exists():
            MORE.write_text("id,sure,left,top,right,bottom,width,height\n")
    todo = photos_to_use({source: count for source, count in counts.items() if count}, args.seed)
    if args.folder:
        todo = [("own", str(p)) for p in sorted(args.folder.expanduser().iterdir()) if p.suffix.lower() in PHOTO_KINDS] + todo
    made = sum(1 for _ in ITEMS.glob("*.webp"))
    for n, (source, path) in enumerate(todo, start=1):
        if path in done:
            continue
        done.add(path)
        with Image.open(path) as opened:
            photo = ImageOps.exif_transpose(opened).convert("RGB")  # upright, and no bigger than the chain works at
        photo.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
        found = candidates(photo, models, say=lambda *_: None)
        rows, more = [], []
        for candidate in found:
            made += 1
            name = f"{made:04d}"
            (ITEMS / f"{name}.webp").write_bytes(to_webp(candidate.sticker))
            crop = candidate.crop.copy()
            crop.thumbnail((512, 512))
            crop.save(ITEMS / f"{name}.jpg", quality=85)
            rows.append([name, source, path, candidate.label])
            more.append([name, f"{candidate.sure:.3f}", *candidate.box, photo.width, photo.height])
        with LIST.open("a", newline="") as f:
            # A photo with no candidates still gets a row, so it is not redone.
            csv.writer(f).writerows(rows or [["", source, path, ""]])
        if args.generous and more:
            with MORE.open("a", newline="") as f:
                csv.writer(f).writerows(more)
        print(f"photo {n}/{len(todo)} ({source}): {len(found)} candidates, {made} so far", flush=True)
    print(f"done: {made} candidates in {ITEMS}")


if __name__ == "__main__":
    main()
