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

from PIL import Image

from cutout import boxed, data

from . import find as florence_finder
from .train_own import MORE, MORE_LIST, listing

TASK = "<OD>"


def photo_files(which: str) -> list:
    if which == "more":
        return [MORE / item["file"] for item in json.loads(MORE_LIST.read_text())]
    return [boxed.COCO / "val2017" / item["file"] for item in listing()[which]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Save Florence-2's boxes as lessons for our finder")
    parser.add_argument("which", choices=("train", "more"))
    args = parser.parse_args()

    out = boxed.COCO / f"teacher_{args.which}.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    files = [f for f in photo_files(args.which) if f.name not in done]
    print(f"{len(done)} photos already done, {len(files)} to go", flush=True)
    if not files:
        return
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
