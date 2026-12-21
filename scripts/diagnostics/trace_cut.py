"""For every real thing the finder boxed but that did not become a good sticker: at which step was it lost?"""
import collections
import sys

import numpy as np
from PIL import Image

from cutout.predict import cut_out_boxed
from finder import own
from judge import measure
from pipeline import run as chain
from sticker.make import tidy

truth = measure.read_truth("exam")
models = measure.load_chain()
iou = lambda a, b: float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def cut_mask(photo, box, tidied):
    """The part of the photo our cutter keeps for this box, before or after the tidy-up."""
    frame = chain.with_room(box, *photo.size)
    cut = cut_out_boxed(models.cutter, models.size, photo, box, frame, models.dev)
    kept = float(np.asarray(cut.getchannel("A")).mean()) / 255
    if tidied:
        try:
            cut = tidy(cut)
        except ValueError:
            return np.zeros((photo.height, photo.width), bool), kept
    whole = Image.new("L", photo.size, 0)
    whole.paste(cut.getchannel("A"), frame[:2])
    return np.asarray(whole) >= 128, kept


why = collections.Counter()
sizes = collections.defaultdict(list)
ceiling = []
examples = collections.defaultdict(list)
things_all = boxed = good = 0
for path in measure.photo_lists()["exam"]:
    entry = truth.get(path.name)
    if entry is None:
        continue
    photo = measure.open_photo(path)
    if photo.size != (entry["width"], entry["height"]):
        continue
    W, H = photo.size
    found = own.find(models.own_finder, photo, models.dev, own.GENEROUS_MARK, pieces=True)
    plain = [f for f in found if f["label"] not in ("face", "thing")]
    regions = [f for f in found if f["label"] not in chain.FACES]
    kept = chain.filter_regions(regions, W, H)
    stickers = [measure.shown(c, photo.size) for c in chain.candidates(photo, models, say=lambda *_: None)]
    for t in entry["things"]:
        if t["crowd"]:
            continue
        page = measure.sheet(t["shape"], W, H)
        if not page.any():
            continue
        ys, xs = np.where(page)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if min(box[2] - box[0], box[3] - box[1]) < chain.MIN_SIDE or (box[2] - box[0]) * (box[3] - box[1]) < chain.MIN_SHARE * W * H:
            continue
        things_all += 1
        # What a perfect cutter could reach at 128 x 128: the true shape squeezed to that size and stretched back.
        frame = chain.with_room(box, W, H)
        true_part = Image.fromarray((page * 255).astype(np.uint8)).crop(frame)
        back = np.asarray(true_part.resize((128, 128), Image.Resampling.BILINEAR).resize(true_part.size, Image.Resampling.BILINEAR)) >= 128
        ceiling.append(iou(back, np.asarray(true_part) >= 128))
        matching = [f for f in plain if chain.overlap(box, f["box"]) >= 0.5]
        if not matching:
            continue
        boxed += 1
        if max((iou(m, page) for m in stickers), default=0.0) >= 0.5:
            good += 1
            continue
        side = min(box[2] - box[0], box[3] - box[1])
        matching_kept = [r for r in kept if chain.overlap(box, r["box"]) >= 0.5]
        if not matching_kept:
            small = all(min(f["box"][2] - f["box"][0], f["box"][3] - f["box"][1]) < chain.MIN_SIDE or chain.area(f["box"]) < chain.MIN_SHARE * W * H for f in matching)
            reason = "1 its box was thrown away as too small (under 96 px)" if small else "2 its box was thrown away as a copy of another box"
        else:
            raw = max(iou(cut_mask(photo, r["box"], False)[0], page) for r in matching_kept)
            tid = max(iou(cut_mask(photo, r["box"], True)[0], page) for r in matching_kept)
            exact_raw = iou(cut_mask(photo, box, False)[0], page)
            exact_tid = iou(cut_mask(photo, box, True)[0], page)
            if tid >= 0.5:
                reason = "6 cut was good, lost afterwards (skipped as empty, or dropped as a repeat)"
            elif raw >= 0.5:
                reason = "5 cut was good, the tidy-up spoiled it"
            elif exact_tid >= 0.5:
                reason = "3 cutter fails on the finder's rough box, works on an exact box"
            else:
                reason = "4 cutter fails even on an exact box"
        why[reason] += 1
        sizes[reason].append(side)
        if len(examples[reason]) < 6:
            examples[reason].append(f"{path.name}:{t['kind']}:{side}px")

lost = boxed - good
print(f"{things_all} sticker-size things | boxed by the finder {boxed} | good sticker {good} | boxed but no good sticker {lost} ({lost / things_all:.0%} of all things)")
for reason, count in sorted(why.items()):
    print(f"  {count:>4} ({count / max(lost, 1):>4.0%})  {reason[2:]:<78} typical short side {int(np.median(sizes[reason]))} px | e.g. {', '.join(examples[reason][:3])}")
ceiling = np.array(ceiling)
print(f"a PERFECT cutter working at 128 x 128: overlap with the true shape {ceiling.mean():.3f} on average; {np.mean(ceiling < 0.9):.0%} of things under 0.90, {np.mean(ceiling < 0.8):.0%} under 0.80")
