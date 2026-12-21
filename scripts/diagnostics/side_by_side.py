"""20 random exam photos: our finder's boxes next to the ready-made D-FINE nano's.

    PYTHONPATH=. python scripts/diagnostics/side_by_side.py [out folder]

Three panels per photo: our finder with one look (pass mark 0.3), our finder as the
app uses it (five looks, pass mark 0.2), D-FINE nano (one look at 640 px, pass mark 0.3).
White: the true boxes of sticker-size things. Green: a box that overlaps a true box
by half or more. Red: a box that does not. Blue: our finder's face and other-thing
boxes, which COCO has no truth for.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import DFineForObjectDetection

from cutout import boxed, data
from finder import own
from finder.train_own import MIN_SHARE, MIN_SIDE, listing, overlap

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else data.ROOT / "runs" / "diagnostics" / "side_by_side"
OUT.mkdir(parents=True, exist_ok=True)
dev = data.device()
ours = own.load(own.DEFAULT, dev)
dfine = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(dev).eval()
names = dfine.config.id2label
listed = listing()["exam"]
picks = sorted(np.random.default_rng(0).choice(len(listed), 20, replace=False).tolist())
big = lambda b: (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE


@torch.no_grad()
def dfine_boxes(image: Image.Image) -> list[tuple]:
    x = torch.from_numpy(np.asarray(image.resize((640, 640), Image.Resampling.BILINEAR))).to(dev).permute(2, 0, 1)[None].float() / 255
    out = dfine(pixel_values=x)
    sure, kind = out.logits[0].sigmoid().max(dim=-1)
    found = [((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), names[k], p) for p, k, (cx, cy, w, h) in zip(sure.tolist(), kind.tolist(), out.pred_boxes[0].tolist()) if p > 0.3]
    return [f for f in found if big(f[0])]


def our_boxes(image: Image.Image, **how) -> list[tuple]:
    found = [((f["box"][0] / image.width, f["box"][1] / image.height, f["box"][2] / image.width, f["box"][3] / image.height), f["label"], f["sure"]) for f in own.find(ours, image, dev, **how)]
    return [f for f in found if f[1] in ("face", "thing") or big(f[0])]


def panel(image: Image.Image, truths: list[tuple], found: list[tuple], title: str, tall: int = 420) -> Image.Image:
    wide = round(image.width * tall / image.height)
    page = image.resize((wide, tall), Image.Resampling.BILINEAR).copy()
    pen = ImageDraw.Draw(page)
    px = lambda b: (b[0] * wide, b[1] * tall, b[2] * wide, b[3] * tall)
    for t in truths:
        pen.rectangle(px(t), outline=(0, 0, 0), width=4)
        pen.rectangle(px(t), outline=(255, 255, 255), width=2)
    marked = [f for f in found if f[1] not in ("face", "thing")]
    for box, label, sure in found:
        colour = (60, 120, 255) if label in ("face", "thing") else (0, 220, 0) if any(overlap(t, box) >= 0.5 for t in truths) else (255, 40, 40)
        pen.rectangle(px(box), outline=colour, width=3)
        pen.text((box[0] * wide + 4, box[1] * tall + 3), f"{label} {sure:.2f}", fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    hit = sum(any(overlap(t, f[0]) >= 0.5 for f in marked) for t in truths)
    strip = Image.new("RGB", (wide, tall + 44), (20, 20, 20))
    strip.paste(page, (0, 44))
    pen = ImageDraw.Draw(strip)
    pen.text((6, 4), title, fill=(255, 255, 255))
    pen.text((6, 22), f"found {hit} of {len(truths)} true things | {len(marked)} boxes, {sum(any(overlap(t, f[0]) >= 0.5 for t in truths) for f in marked)} right", fill=(255, 255, 255))
    return strip


totals = {"ours, one look": [0, 0], "ours, as the app": [0, 0], "D-FINE nano": [0, 0]}
for count, n in enumerate(picks, start=1):
    item = listed[n]
    with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
        image = opened.convert("RGB")
    truths = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]]
    sets = (("ours, one look", "OUR FINDER, one look at 224 px, pass mark 0.3", our_boxes(image)),
            ("ours, as the app", "OUR FINDER as the app runs it: 5 looks, pass mark 0.2", our_boxes(image, pass_mark=own.GENEROUS_MARK, pieces=True)),
            ("D-FINE nano", "D-FINE NANO as downloaded, one look at 640 px, pass mark 0.3", dfine_boxes(image)))
    panels = [panel(image, truths, found, title) for _, title, found in sets]
    for key, _, found in sets:
        totals[key][0] += sum(any(overlap(t, f[0]) >= 0.5 for f in found if f[1] not in ("face", "thing")) for t in truths)
        totals[key][1] += len(truths)
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), panels[0].height), (255, 255, 255))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width + 8
    path = OUT / f"{count:02d}_{item['file']}"
    sheet.save(path, quality=90)
    print(f"{path.name}: {len(truths)} true things", flush=True)
(OUT / "picked.txt").write_text("exam photos picked with numpy.random.default_rng(0).choice(500, 20, replace=False), sorted:\n" + "\n".join(listed[n]["file"] for n in picks) + "\n")
print("on these 20 photos:", ", ".join(f"{k} found {v[0]} of {v[1]}" for k, v in totals.items()))
print(f"saved in {OUT}")
