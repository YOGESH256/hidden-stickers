"""A ready-made small finder (D-FINE nano, trained on all of COCO by its makers) on OUR exam. A reference point, nothing more."""
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import DFineForObjectDetection

from cutout import boxed, data
from finder.exam_own import show, tally
from finder.train_own import MIN_SHARE, MIN_SIDE, listing

NAME = "ustc-community/dfine-nano-coco"
dev = data.device()
model = DFineForObjectDetection.from_pretrained(NAME).to(dev).eval()
print(f"{NAME}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} million numbers", flush=True)
listed = listing()["exam"]
truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]] for item in listed]
big = lambda b: (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE

for side in [int(s) for s in sys.argv[1:]] or [640]:
    scored, spent = [], 0.0
    for start in range(0, len(listed), 16):
        batch = []
        for item in listed[start:start + 16]:
            with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
                batch.append(np.asarray(opened.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)))
        x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255  # this family of finders wants plain 0..1 pixels
        started = time.perf_counter()
        with torch.no_grad():
            out = model(pixel_values=x)
        sure = out.logits.sigmoid().max(dim=-1).values.cpu()  # for each of its 300 guesses: how sure of its best kind
        boxes = out.pred_boxes.cpu()  # centre x, centre y, width, height as shares of the photo
        spent += time.perf_counter() - started
        for s, b in zip(sure, boxes):
            guesses = [(float(p), (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))) for p, (cx, cy, w, h) in zip(s, b)]
            scored.append(sorted([g for g in guesses if big(g[1])], reverse=True))
    print(f"\nshown the photo at {side} px ({spent / len(listed) * 1000:.0f} ms a photo on this Mac's graphics chip)")
    show("its 5 surest boxes a photo", tally([[b for _, b in f[:5]] for f in scored], truths))
    show("its 10 surest boxes a photo", tally([[b for _, b in f[:10]] for f in scored], truths))
    show("boxes it is at least 0.3 sure of", tally([[b for p, b in f if p > 0.3] for f in scored], truths))
