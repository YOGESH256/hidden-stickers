"""If the finder painted its answer PERFECTLY, how many things would the reading-off step give back?"""
import numpy as np
import torch

from finder import own
from finder.train_own import load, overlap, targets

photos, boxes = load("exam")
heat, centres = targets(boxes)
answer = torch.full((len(boxes), own.OUTPUTS_EXTRA, own.GRID, own.GRID), -9.0)
answer[:, 0] = torch.logit(heat[:, 0].clamp(1e-4, 1 - 1e-4))
for n, y, x, w, h, kind in centres.tolist():
    n, y, x = int(n), int(y), int(x)
    answer[n, 1, y, x], answer[n, 2, y, x] = float(np.log(w / (1 - w + 1e-6) + 1e-9)), float(np.log(h / (1 - h + 1e-6) + 1e-9))
    answer[n, 3 + int(kind), y, x] = 9.0
found = own.read_boxes(answer)
truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in photo if kind >= 0] for photo in boxes]
things = sum(len(t) for t in truths)
hit = sum(any(overlap(t, g["box"]) >= 0.5 for g in f) for f, ts in zip(found, truths) for t in ts)
print(f"perfect painting, read off as the app does: found {hit / things:.1%} of {things} things, {sum(len(f) for f in found) / len(found):.1f} boxes per photo")
