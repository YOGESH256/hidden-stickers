"""How wrong are a finder's boxes, side by side, and how much of a thing falls outside the view the cutter is given?

    PYTHONPATH=. python scripts/diagnostics/box_errors.py ours     # our finder as the app runs it (five looks, pass mark 0.2)
    PYTHONPATH=. python scripts/diagnostics/box_errors.py dfine    # D-FINE nano, one look at 640 px, pass mark 0.3

For every sticker-size thing in the 500 exam photos that the finder boxed (its best
box overlaps the true box by half or more): how far each side of that box is from
the true side, as a share of the thing's width or height. The true box is the box
round COCO's outline of the thing. The spread of those errors is what the cutter's
wobbly-box training (cutout/boxed.py, WOBBLE) is set from.
"""
import sys

import numpy as np
import torch
from PIL import Image

from finder import own
from judge import measure
from pipeline.run import MIN_SHARE, MIN_SIDE, overlap

which = sys.argv[1] if len(sys.argv) > 1 else "ours"
truth = measure.read_truth("exam")
models = measure.load_chain()

if which == "dfine":
    from transformers import DFineForObjectDetection

    dfine = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(models.dev).eval()

    @torch.no_grad()
    def boxes_in(photo: Image.Image) -> list[tuple]:
        x = torch.from_numpy(np.asarray(photo.resize((640, 640), Image.Resampling.BILINEAR))).to(models.dev).permute(2, 0, 1)[None].float() / 255
        out = dfine(pixel_values=x)
        sure = out.logits[0].sigmoid().max(dim=-1).values
        W, H = photo.size
        return [(max(0, round((cx - w / 2) * W)), max(0, round((cy - h / 2) * H)), min(W, round((cx + w / 2) * W)), min(H, round((cy + h / 2) * H)))
                for p, (cx, cy, w, h) in zip(sure.tolist(), out.pred_boxes[0].tolist()) if p > 0.3]

    print("finder: D-FINE nano as downloaded, one look at 640 px, pass mark 0.3")
else:
    def boxes_in(photo: Image.Image) -> list[tuple]:
        return [f["box"] for f in own.find(models.own_finder, photo, models.dev, own.GENEROUS_MARK, pieces=True) if f["label"] not in ("face", "thing")]

    print("finder: ours (runs/finder_224_faces), as the app runs it: five looks at 224 px, pass mark 0.2")

errs, ious, lost, things = [], [], {0.08: [], 0.15: [], 0.25: [], 0.35: []}, 0
for path in measure.photo_lists()["exam"]:
    entry = truth.get(path.name)
    if entry is None:
        continue
    photo = measure.open_photo(path)
    if photo.size != (entry["width"], entry["height"]):
        continue
    W, H = photo.size
    found = boxes_in(photo)
    for t in entry["things"]:
        if t["crowd"]:
            continue
        page = measure.sheet(t["shape"], W, H)
        if not page.any():
            continue
        ys, xs = np.where(page)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        w, h = box[2] - box[0], box[3] - box[1]
        if min(w, h) < MIN_SIDE or w * h < MIN_SHARE * W * H:
            continue
        things += 1
        if not found:
            continue
        best = max(found, key=lambda g: overlap(box, g))
        o = overlap(box, best)
        if o < 0.5:
            continue
        ious.append(o)
        # per side: plus = the finder's box reaches further out than the thing does
        errs.append(((box[0] - best[0]) / w, (box[1] - best[1]) / h, (best[2] - box[2]) / w, (best[3] - box[3]) / h))
        bw, bh = best[2] - best[0], best[3] - best[1]
        for room in lost:
            l, tp, r, b = max(0, round(best[0] - bw * room)), max(0, round(best[1] - bh * room)), min(W, round(best[2] + bw * room)), min(H, round(best[3] + bh * room))
            lost[room].append(1 - page[tp:b, l:r].sum() / page.sum())
E, I = np.array(errs), np.array(ious)
print(f"{things} sticker-size things; {len(E)} of them boxed (overlap 0.5 or more) = {len(E) / things:.0%}. Box overlap with the true box: middle {np.median(I):.2f}; under 0.7: {(I < .7).mean():.0%}; over 0.85: {(I > .85).mean():.0%}")
for name, col in zip(("left", "top", "right", "bottom"), E.T):
    print(f"  {name:<7} side: on average {col.mean():+.3f} of the thing's size (plus = box too big), spread {col.std():.3f}; cuts into the thing by over 10% in {(col < -.1).mean():.0%} of boxes")
print(f"  all sides together: spread {E.std():.3f}, average {E.mean():+.3f}; a box that cuts into the thing by over 10% on some side: {(E.min(1) < -.1).mean():.0%}")
print(f"  size of the error whatever its direction: middle {np.median(np.abs(E)):.3f}, 90 in 100 under {np.percentile(np.abs(E), 90):.3f}, 99 in 100 under {np.percentile(np.abs(E), 99):.3f}")
for room, v in lost.items():
    v = np.array(v)
    print(f"  view = box grown by {room:.0%}: on average {v.mean():.1%} of the thing is outside the view; over a tenth of the thing outside in {(v > .1).mean():.0%} of cases")
