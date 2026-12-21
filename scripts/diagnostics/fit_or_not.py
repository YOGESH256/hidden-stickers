"""Does the finder find things on the photos it was TRAINED on? And a pass-mark-free comparison of finders."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cutout import boxed, data
from finder import own
from finder.train_own import HELD_BACK, load, overlap, store_for

dev = data.device()
ROOT = data.ROOT
SIZES = (("small", 0.0, 0.05), ("medium", 0.05, 0.20), ("large", 0.20, 9))


def guesses(model, photos, ids):
    out = []
    with torch.no_grad():
        for start in range(0, len(ids), 32):
            pick = np.sort(ids[start:start + 32])
            x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[pick])).to(dev))
            x = F.interpolate(x, size=(model.size, model.size), mode="bilinear", align_corners=False)
            for found in own.read_boxes(model(x), pass_mark=0.02, most=30):
                out.append([(g["sure"], g["box"]) for g in found if g["kind"] < own.COCO])
    return out


def report(name, found, boxes, ids):
    truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in boxes[n] if 0 <= kind < own.COCO] for n in np.sort(ids)]
    things = sum(len(t) for t in truths)
    row = []
    for label, pick in (("mark 0.3", lambda f: [b for s, b in f if s > 0.3]), ("top 3", lambda f: [b for s, b in f[:3]]), ("top 5", lambda f: [b for s, b in f[:5]]), ("top 10", lambda f: [b for s, b in f[:10]])):
        hit = sum(any(overlap(t, g) >= 0.5 for g in pick(f)) for f, ts in zip(found, truths) for t in ts)
        row.append(f"{label} {hit / things:.0%}")
    by = []
    for label, lo, hi in SIZES:
        ts = [(f, t) for f, tt in zip(found, truths) for t in tt if lo <= (t[2] - t[0]) * (t[3] - t[1]) < hi]
        by.append(f"{label} {sum(any(overlap(t, b) >= 0.5 for s, b in f[:5]) for f, t in ts) / max(len(ts), 1):.0%}")
    print(f"  {name:<34} found: {', '.join(row)}   | top 5 by size: {', '.join(by)}", flush=True)


models = {"round 3 (live, 9k photos)": own.DEFAULT, "colab run 1 (29k photos)": ROOT / "runs/finder_colab_1/best.pt"}
for extra in sys.argv[1:]:
    models[Path(extra).parent.name] = Path(extra)
rng = np.random.default_rng(1)
for name, path in models.items():
    model = own.load(path, dev)
    store = store_for(model.size)
    photos, boxes = load("train", store)
    order = np.random.default_rng(0).permutation(len(photos))
    n_held = max(1, int(len(order) * HELD_BACK))
    held, train = order[:n_held], order[n_held:]
    seen, held = np.sort(rng.permutation(train)[:500]), np.sort(held)
    exam_photos, exam_boxes = load("exam", store)
    more_photos, more_boxes = load("more", store)
    print(f"{name} ({model.size} px)")
    report("photos it was trained on (500)", guesses(model, photos, seen), boxes, seen)
    ids = np.arange(4500, 5000)
    report("extra photos it was trained on (500)", guesses(model, more_photos, ids), more_boxes, ids)
    report("held-back photos (213)", guesses(model, photos, held), boxes, held)
    ids = np.arange(len(exam_photos))
    report("exam photos, never seen (500)", guesses(model, exam_photos, ids), exam_boxes, ids)
