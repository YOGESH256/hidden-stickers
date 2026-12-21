"""The live finder shown the photo at larger sizes, without any new training."""
from PIL import Image

from cutout import boxed, data
from finder import own
from finder.exam_own import tally
from finder.train_own import MIN_SHARE, MIN_SIDE, listing

dev = data.device()
model = own.load(own.DEFAULT, dev)
listed = listing()["exam"]
truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]] for item in listed]
for side in (224, 288, 320, 384):
    own.SIZE, own.GRID = side, side // own.STRIDE
    for mark in (0.3, 0.2):
        things = []
        for item in listed:
            with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
                image = opened.convert("RGB")
            found = own.find(model, image, dev, pass_mark=mark)
            k = 224 / side  # the finder learned sizes at 224 px: a thing it sees as N pixels wide it calls N/224 of the photo
            fix = lambda b: ((b[0] + b[2]) / 2 - (b[2] - b[0]) * k / 2, (b[1] + b[3]) / 2 - (b[3] - b[1]) * k / 2, (b[0] + b[2]) / 2 + (b[2] - b[0]) * k / 2, (b[1] + b[3]) / 2 + (b[3] - b[1]) * k / 2)
            shares = [(fix((f["box"][0] / image.width, f["box"][1] / image.height, f["box"][2] / image.width, f["box"][3] / image.height)), f["label"]) for f in found]
            size = lambda b: ((b[2] - b[0]) * (b[3] - b[1]), min(b[2] - b[0], b[3] - b[1]))
            things.append([b for b, label in shares if label not in ("face", "thing") and size(b)[0] >= MIN_SHARE and size(b)[1] >= MIN_SIDE])
        r = tally(things, truths)
        sizes = ", ".join(f"{k.split(',')[0]} {v[0]:.0%}" for k, v in r["by size"].items())
        print(f"{side} px, pass mark {mark}: found {r['found']:.0%}, right {r['right']:.0%}, {r['per photo']:.1f} per photo ({sizes})", flush=True)
