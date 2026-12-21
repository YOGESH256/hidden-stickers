"""Can the finder learn 200 photos by heart? No random cutting: the very same pictures every pass."""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from cutout import data
from finder import own, teach
from finder.train_own import HELD_BACK, load, loss_fn, overlap, targets

dev = data.device()
COUNT, PASSES, BATCH = 200, int(sys.argv[1]) if len(sys.argv) > 1 else 60, 16
photos, boxes = load("train")
order = np.random.default_rng(0).permutation(len(photos))
train = order[max(1, int(len(order) * HELD_BACK)):]
ids = np.sort(np.random.default_rng(1).permutation(train)[:COUNT])
x_all = F.interpolate(data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[ids]))), size=(own.SIZE, own.SIZE), mode="bilinear", align_corners=False)
b_all = boxes[ids].copy()
truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in photo if 0 <= kind < own.COCO] for photo in b_all]
things = sum(len(t) for t in truths)


def found(model):
    model.eval()
    hit = right = proposed = 0
    small = [0, 0]
    with torch.no_grad():
        for start in range(0, COUNT, 32):
            for guesses, ts in zip(own.read_boxes(model(x_all[start:start + 32].to(dev))), truths[start:start + 32]):
                gs = [g["box"] for g in guesses if g["kind"] < own.COCO]
                proposed += len(gs)
                right += sum(any(overlap(t, g) >= 0.5 for t in ts) for g in gs)
                for t in ts:
                    ok = any(overlap(t, g) >= 0.5 for g in gs)
                    hit += ok
                    if (t[2] - t[0]) * (t[3] - t[1]) < 0.05:
                        small[0] += ok
                        small[1] += 1
    return f"found {hit / things:.0%} of {things} things (small ones {small[0] / max(small[1], 1):.0%}), {right / max(proposed, 1):.0%} of boxes right"


model = own.load(own.DEFAULT, dev)
print(f"the live finder on {COUNT} photos it was trained on, before: {found(model)}", flush=True)
optimiser = torch.optim.Adam(model.parameters(), lr=3e-4)
taught = torch.zeros(BATCH, dtype=torch.bool)
rng = np.random.default_rng(0)
started = time.perf_counter()
for epoch in range(1, PASSES + 1):
    model.train()
    total = 0.0
    shuffled = rng.permutation(COUNT)
    for start in range(0, COUNT, BATCH):
        pick = np.sort(shuffled[start:start + BATCH])
        heat, centres = targets(b_all[pick])
        answer = model(x_all[pick].to(dev))
        loss, parts = loss_fn(answer, heat.to(dev), centres.to(dev), taught[: len(pick)].to(dev))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        total += loss.item()
    if epoch % 10 == 0 or epoch == 1:
        print(f"pass {epoch:>3}: loss {total / (COUNT / BATCH):.2f} | {found(model)} | {(time.perf_counter() - started) / 60:.1f} min", flush=True)
