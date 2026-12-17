"""Make a pile of sticker candidates for a person to mark good or bad.

    python -m judge.collect

Runs steps 1 to 4 of the chain (find, filter, crop, cut out) over photos the
cut-out model never trained on, and saves every candidate sticker, good or
bad, into data/judge/items/. Run `python -m judge.label` next.

Photos come from the three datasets already on disk: objects (the DUTS photos
held back during training), pets (the test set) and people (P3M-500-P).
Safe to stop and run again: photos already done are skipped.
"""

import argparse
import csv

import numpy as np
from PIL import Image

from cutout import data, mix
from cutout.train_mix import HELD_BACK
from pipeline.run import CUTTER, candidates, load_models
from sticker.make import to_webp

FOLDER = data.ROOT / "data" / "judge"
ITEMS = FOLDER / "items"
LIST = FOLDER / "items.csv"  # one row per candidate: id, dataset, photo, label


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
        else:
            files = [p for p, _ in mix.pairs(source, "exam")]
        picks = rng.choice(len(files), min(count, len(files)), replace=False)
        chosen += [(source, str(files[i])) for i in picks]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Make sticker candidates to label")
    parser.add_argument("--objects", type=int, default=120)
    parser.add_argument("--pets", type=int, default=60)
    parser.add_argument("--people", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ITEMS.mkdir(parents=True, exist_ok=True)
    done = set()
    if LIST.exists():
        with LIST.open() as f:
            done = {row["photo"] for row in csv.DictReader(f)}
    else:
        LIST.write_text("id,dataset,photo,label\n")

    models = load_models(CUTTER, judge=None, captions=False)
    todo = photos_to_use({"duts": args.objects, "pets": args.pets, "p3m": args.people}, args.seed)
    made = sum(1 for _ in ITEMS.glob("*.webp"))
    for n, (source, path) in enumerate(todo, start=1):
        if path in done:
            continue
        with Image.open(path) as opened:
            photo = opened.convert("RGB")
        found = candidates(photo, models, say=lambda *_: None)
        rows = []
        for candidate in found:
            made += 1
            name = f"{made:04d}"
            (ITEMS / f"{name}.webp").write_bytes(to_webp(candidate.sticker))
            crop = candidate.crop.copy()
            crop.thumbnail((512, 512))
            crop.save(ITEMS / f"{name}.jpg", quality=85)
            rows.append([name, source, path, candidate.label])
        with LIST.open("a", newline="") as f:
            # A photo with no candidates still gets a row, so it is not redone.
            csv.writer(f).writerows(rows or [["", source, path, ""]])
        print(f"photo {n}/{len(todo)} ({source}): {len(found)} candidates, {made} so far", flush=True)
    print(f"done: {made} candidates in {ITEMS}")


if __name__ == "__main__":
    main()
