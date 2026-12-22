"""Does keeping a person who sits behind another help or hurt? The app with and without that rule.

    PYTHONPATH=. python scripts/diagnostics/second_person.py [LOOK.jpg]

The finder drops a person box that lies mostly inside a surer person box: usually half a person, or the
same person twice. It also dropped real people sitting behind someone. The rule in finder/ready.py
(another_person) brings such a box back when its face would otherwise be on no person's sticker.

Both ways are run on the 500 exam photos. Where they agree nothing can
change, so only the photos where they differ go through cutting, judging and removing repeats.
Every sticker that appears or disappears is marked against COCO's outlines, as in app_chain.py.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

look, sys.argv = (sys.argv[1] if len(sys.argv) > 1 else None), sys.argv[:1]
# app_chain.py measures as soon as it is loaded; its tools are everything above its list of variants.
exec((Path(__file__).parent / "app_chain.py").read_text().split("\nVARIANTS = [")[0])  # noqa: S102
from finder import ready  # noqa: E402

finders = ready.load(dev)
rows, pictures = [], []
total = 0
def both(path):
    photo = measure.open_photo(path)
    return path, photo.size, finders.find(photo, behind=False), finders.find(photo)


for part in ("exam",):
    truth_part, paths = measure.read_truth(part), measure.photo_lists()[part]
    with ThreadPoolExecutor(3) as pool:
        looked = list(pool.map(both, paths))
    differ = things_all = good_old = good_new = junk = heads = 0
    n = 0
    for path, size, old, new in looked:
        entry = truth_part.get(path.name)
        if entry is None:
            continue
        if size != (entry["width"], entry["height"]):
            continue
        n += 1
        if old == new:
            continue
        photo = measure.open_photo(path)
        differ += 1
        W, H = photo.size
        pages = [p for p in (measure.sheet(t["shape"], W, H) for t in entry["things"] if not t["crowd"]) if p.any()]
        work = Photo(photo)
        before, after = (sheet(work.candidates(f), True)[0] for f in (old, new))
        fit = lambda group: [max((iou(measure.shown(c, photo.size), p) for c in group if c.label != "face"), default=0.0) >= 0.5 for p in pages]
        a, b = fit(before), fit(after)
        good_old, good_new = good_old + sum(a), good_new + sum(b)
        boxes = {tuple(f["box"]) for f in old}
        extra = [c for c in after if c.label != "face" and tuple(c.box) not in boxes]
        for c in extra:
            best = max((iou(measure.shown(c, photo.size), p) for p in pages), default=0.0)
            junk += best < 0.25
            rows.append((part, path.name, c.score, best))
            pictures.append((photo, c, best))
    print(f"{part}: {n} photos | the two ways differ on {differ} | on those, things with a good sticker: {good_old} before, {good_new} after | new stickers that fit nothing: {junk}")
print("\nEvery sticker the new rule adds (judge's score, overlap with the true outline it fits best):")
for part, name, score, best in rows:
    print(f"  {part} {name}  judge {score:.2f}  overlap {best:.2f}  {'good' if best >= .5 else 'junk' if best < .25 else 'partly'}")
if look and pictures:
    page = Image.new("RGB", (4 * 480, ((len(pictures) + 3) // 4) * 250), (120, 170, 150))
    for i, (photo, c, best) in enumerate(pictures):
        x, y = i % 4 * 480, i // 4 * 250
        small = photo.copy(); d = ImageDraw.Draw(small); d.rectangle(c.box, outline="yellow", width=4); small.thumbnail((250, 230))
        page.paste(small, (x + 4, y + 16)); s = c.sticker.resize((215, 215)); page.paste(s, (x + 258, y + 20), s)
        ImageDraw.Draw(page).text((x + 6, y + 3), f"overlap {best:.2f}  judge {c.score:.2f}", fill="black")
    page.save(look, quality=88)
