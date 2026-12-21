"""Are the 500 exam photos in any list a model of ours learned from? Prints every overlap count.

    PYTHONPATH=. python scripts/diagnostics/leak_check.py
"""
import csv
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from cutout import boxed, data
from finder.train_own import HELD_BACK, MORE, MORE_LIST, listing

split = listing()
exam = {item["file"] for item in split["exam"]}
print(f"exam photos (finder.train_own.listing): {len(exam)}")
cutter_exam = {item["file"] for item in json.loads((data.CACHE / "boxed_exam_list.json").read_text())}
print(f"exam photos (cutter's list, data/cache/boxed_exam_list.json): {len(cutter_exam)} | the same set: {exam == cutter_exam}")
print(f"all exam files exist in data/coco/val2017: {all((boxed.COCO / 'val2017' / f).exists() for f in exam)}")


def report(name: str, files) -> None:
    files = set(files)
    print(f"  {name:<78} {len(files):>7} photos | shared with the exam: {len(files & exam)}")


print("\nFINDER, lists it learned from:")
train = [item["file"] for item in split["train"]]
order = np.random.default_rng(0).permutation(len(train))
n_held = max(1, int(len(order) * HELD_BACK))
report("val2017 photos used to train (listing()['train'], minus the 213 held back)", [train[i] for i in order[n_held:]])
report("the 213 held back to pick the best pass", [train[i] for i in order[:n_held]])
more = [item["file"] for item in json.loads(MORE_LIST.read_text())]
report("extra train2017 photos (data/coco/more_list.json)", more)
report("Florence-2 box lessons, first set (data/coco/teacher_train.json)", json.loads((boxed.COCO / "teacher_train.json").read_text()).keys())
report("Florence-2 box lessons, extra set (data/coco/teacher_more.json)", json.loads((boxed.COCO / "teacher_more.json").read_text()).keys())
big = boxed.COCO / "annotations" / "instances_train2017.json"
if big.exists():
    with big.open() as f:
        report("ALL of COCO train2017 (the Colab runs drew their 20,000 more from here)", [p["file_name"] for p in json.load(f)["images"]])
with (boxed.COCO / boxed.OUTLINES).open() as f:
    val = {p["file_name"] for p in json.load(f)["images"]}
print(f"  exam photos that are in COCO val2017's own list: {len(exam & val)} of {len(exam)}")

print("\nCUTTER, lists it learned from:")
report("COCO things used to train the box-aware cutter (boxed_train_list.json)", [item["file"] for item in json.loads((data.CACHE / "boxed_train_list.json").read_text())])

print("\nJUDGE (does not affect any finder or chain number; listed for completeness):")
for name, pattern in (("stickers scored by the teacher (data/judge/distil)", "distil/part_*.npz"), ("stickers measured against outlines (data/judge/measured)", "measured/*.npz")):
    photos = set()
    for part in glob.glob(str(data.ROOT / "data" / "judge" / pattern)):
        photos |= {Path(p).name for p in np.load(part, allow_pickle=True)["photo"].tolist()}
    report(name, photos)
with (data.ROOT / "data" / "judge" / "items.csv").open() as f:
    report("hand-labelled stickers, first round (data/judge/items.csv)", [Path(row["photo"]).name for row in csv.DictReader(f)])

print("\nSame picture under another name? (md5 of every file's bytes)")
digest = lambda path: hashlib.md5(path.read_bytes()).hexdigest()
exam_hashes = {digest(boxed.COCO / "val2017" / f) for f in exam}
train_hashes = {digest(boxed.COCO / "val2017" / f) for f in train}
more_hashes = {digest(MORE / f) for f in more if (MORE / f).exists()}
print(f"  exam files identical to a finder training file: {len(exam_hashes & train_hashes)} (val2017 part), {len(exam_hashes & more_hashes)} (extra train2017 part, {len(more_hashes)} files checked)")
