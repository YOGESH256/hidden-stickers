"""Per size class: is a thing pointed at, and is its box good? And what a perfect size guess would give."""
import numpy as np
import torch
import torch.nn.functional as F

from cutout import data
from finder import own
from finder.train_own import load, overlap

dev = data.device()
model = own.load(own.DEFAULT, dev)
photos, boxes = load("exam")
CLASSES = (("small  (<5% of photo)", 0, 0.05), ("medium (5-20%)", 0.05, 0.20), ("large  (>20%)", 0.20, 9))

for mark in (0.3, 0.2):
    tally = {name: dict(things=0, found=0, pointed=0, fixed=0, err=[]) for name, _, _ in CLASSES}
    with torch.no_grad():
        for start in range(0, len(photos), 32):
            x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[start:start + 32])).to(dev))
            x = F.interpolate(x, size=(own.SIZE, own.SIZE), mode="bilinear", align_corners=False)
            for guesses, truth in zip(own.read_boxes(model(x), pass_mark=mark), boxes[start:start + 32]):
                gs = [g["box"] for g in guesses if g["kind"] < own.COCO]
                for cx, cy, w, h, kind in truth:
                    if not 0 <= kind < own.COCO:
                        continue
                    name = next(n for n, lo, hi in CLASSES if lo <= w * h < hi)
                    t = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                    c = tally[name]
                    c["things"] += 1
                    c["found"] += any(overlap(t, g) >= 0.5 for g in gs)
                    # pointed at: a guess whose centre is in the middle half of the true box
                    near = [g for g in gs if abs((g[0] + g[2]) / 2 - cx) < w / 4 and abs((g[1] + g[3]) / 2 - cy) < h / 4]
                    if near:
                        c["pointed"] += 1
                        # the same guesses, given the true width and height but their own centre
                        fixed = [((g[0] + g[2]) / 2 - w / 2, (g[1] + g[3]) / 2 - h / 2, (g[0] + g[2]) / 2 + w / 2, (g[1] + g[3]) / 2 + h / 2) for g in near]
                        c["fixed"] += any(overlap(t, f) >= 0.5 for f in fixed) or any(overlap(t, g) >= 0.5 for g in gs)
                        best = max(near, key=lambda g: overlap(t, g))
                        c["err"].append((abs((best[2] - best[0]) - w) / w + abs((best[3] - best[1]) - h) / h) / 2)
                    else:
                        c["fixed"] += any(overlap(t, g) >= 0.5 for g in gs)
    print(f"\npass mark {mark}")
    print(f"{'size':<24}{'things':>7}{'pointed at':>12}{'good box':>10}{'if size were perfect':>22}{'typical size error':>20}")
    total = dict(things=0, found=0, pointed=0, fixed=0)
    for name, c in tally.items():
        n = max(c["things"], 1)
        print(f"{name:<24}{c['things']:>7}{c['pointed'] / n:>12.0%}{c['found'] / n:>10.0%}{c['fixed'] / n:>22.0%}{np.median(c['err']) if c['err'] else 0:>20.0%}")
        for k in total:
            total[k] += c[k]
    n = total["things"]
    print(f"{'all':<24}{n:>7}{total['pointed'] / n:>12.0%}{total['found'] / n:>10.0%}{total['fixed'] / n:>22.0%}")
