"""For every sticker-size thing in the 500 held-back photos: did the finder box it, and did the cutter then cut it well?"""
import sys, collections
from pathlib import Path
import numpy as np
from finder import own
from judge import measure
from pipeline.run import candidates, MIN_SHARE, MIN_SIDE, overlap

import pipeline.run as chain
from cutout.predict import load_model
truth = measure.read_truth("exam")
models = measure.load_chain()
import os
if os.environ.get("BOX_SLACK"):  # try another allowance for boxes that come out a little small (pipeline/run.py)
    chain.BOX_SLACK = float(os.environ["BOX_SLACK"])
print(f"a box may fall short of the size limits by a factor of {chain.BOX_SLACK}", flush=True)
if len(sys.argv) > 2:
    models.cutter, models.size = load_model(Path(sys.argv[1]), models.dev)
    chain.ROOM = float(sys.argv[2])
    if len(sys.argv) > 3:
        models.own_finder = own.load(Path(sys.argv[3]), models.dev)
    print(f"cutter {sys.argv[1]}, room {chain.ROOM}, finder {sys.argv[3] if len(sys.argv) > 3 else 'round 3'}", flush=True)
rows = []  # (kind, share of photo, boxed normal, boxed generous, best sticker overlap, cut by photo edge)
junk = made = 0
for n, path in enumerate(measure.photo_lists()["exam"], 1):
    entry = truth.get(path.name)
    if entry is None: continue
    photo = measure.open_photo(path)
    if photo.size != (entry["width"], entry["height"]): continue
    W, H = photo.size
    things = []
    for t in entry["things"]:
        if t["crowd"]: continue
        page = measure.sheet(t["shape"], W, H)
        if not page.any(): continue
        ys, xs = np.where(page)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if min(box[2] - box[0], box[3] - box[1]) < MIN_SIDE or (box[2] - box[0]) * (box[3] - box[1]) < MIN_SHARE * W * H: continue
        edge = box[0] <= 1 or box[1] <= 1 or box[2] >= W - 1 or box[3] >= H - 1
        things.append((t["kind"], page, box, edge))
    normal = [f["box"] for f in own.find(models.own_finder, photo, models.dev) if f["label"] not in ("face", "thing")]
    generous = [f["box"] for f in own.find(models.own_finder, photo, models.dev, own.GENEROUS_MARK, pieces=True) if f["label"] not in ("face", "thing")]
    masks = [measure.shown(c, photo.size) for c in candidates(photo, models, say=lambda *_: None)]
    for m in masks:
        made += 1
        best = max(((m & page).sum() / max((m | page).sum(), 1) for _, page, _, _ in things), default=0)
        junk += best < 0.25
    for kind, page, box, edge in things:
        best = max(((m & page).sum() / max((m | page).sum(), 1) for m in masks), default=0.0)
        rows.append((kind, (box[2] - box[0]) * (box[3] - box[1]) / (W * H), any(overlap(box, g) >= 0.5 for g in normal), any(overlap(box, g) >= 0.5 for g in generous), float(best), edge))
kind = np.array([r[0] for r in rows]); share = np.array([r[1] for r in rows]); bn = np.array([r[2] for r in rows]); bg = np.array([r[3] for r in rows]); st = np.array([r[4] for r in rows]); ed = np.array([r[5] for r in rows])
def line(name, m):
    n = int(m.sum())
    if not n: return
    print(f"  {name:<26} {n:>4} things | boxed: normal {bn[m].mean():>4.0%}, generous {bg[m].mean():>4.0%} | good sticker made {(st[m] >= .5).mean():>4.0%} | boxed but cut badly {(bg[m] & (st[m] < .5)).mean():>4.0%} | never boxed {(~bg[m]).mean():>4.0%}")
print(f"{len(rows)} sticker-size things; {made} stickers made, {junk / max(made, 1):.0%} of them match no thing")
line("ALL", np.ones(len(rows), bool))
print("by size:")
line("small (under 5% of photo)", share < .05); line("medium (5 to 20%)", (share >= .05) & (share < .2)); line("large (over 20%)", share >= .2)
print("cut off by the photo edge or not:")
line("whole in the photo", ~ed); line("touches the photo edge", ed)
print("by kind (20 or more things):")
for k, c in collections.Counter(kind.tolist()).most_common():
    if c >= 20: line(k, kind == k)
group = {"people": {"person"}, "pets and animals": {"cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bird"}, "vehicles": {"car", "bus", "truck", "train", "motorcycle", "bicycle", "airplane", "boat"}, "food": {"banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"}, "furniture": {"chair", "couch", "bed", "dining table", "toilet", "tv", "potted plant"}}
print("by group:")
for g, ks in group.items(): line(g, np.isin(kind, list(ks)))
line("everything else", ~np.isin(kind, [k for ks in group.values() for k in ks]))
