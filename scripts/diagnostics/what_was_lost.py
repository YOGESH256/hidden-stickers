"""What exactly did the finder lose when it was taught faces? Stock against taught, thing by thing.

    PYTHONPATH=. python scripts/diagnostics/what_was_lost.py runs/dfine_faces_run1/dfine_faces_pick.onnx

On the 713 photos neither finder has learned from (the 500 exam photos and the 213 held-back ones),
for every true sticker-size thing: does each finder box it (overlap half or more), how sure is it,
does it give the right name, how well does the box fit? Then the things are split in ways that
tell causes apart:

  photos with a face / without any face or person   if faces crowd out other things, the loss should
                                                     sit in photos that have faces, not in the others
  people / animals / other things                    the same question by kind
  sureness, name, fit of the box                     is the finder less sure, naming worse, or boxing worse?

The taught finder's face guesses are left out throughout: this is about the 80 kinds only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from cutout import boxed, data
from finder import own

FACE, PERSON, ANIMALS = 80, 0, set(range(14, 24))
MIN_SHARE, MIN_SIDE = 0.01, 0.06
# The stock finder as it was in the app before 21 December. site/models/dfine.onnx is now the taught one.
STOCK = data.ROOT / "runs" / "site_before_faces" / "models" / "dfine.onnx"
NOTES = [data.ROOT / "data" / "dfine_faces" / name for name in ("instances_val.json", "instances_held.json")]


def overlap(a, b) -> float:
    shared = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    together = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / together if together > 0 else 0.0


big = lambda b: (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE


def guesses(path, photos) -> dict:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = {}
    for file in photos:
        with Image.open(boxed.COCO / "val2017" / file) as opened:
            x = (np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        scores, boxes = session.run(["scores", "boxes"], {"picture": x})
        sure = 1 / (1 + np.exp(-scores[0]))
        out[file] = [(float(p.max()), int(p.argmax()), (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))) for p, (cx, cy, w, h) in zip(sure, boxes[0]) if p.max() > 0.05 and int(p.argmax()) != FACE]
    return out


def main() -> None:
    photos = {}  # file -> {"things": [(box, kind)], "all": [box of every COCO thing], "faces": n, "people": n}
    for path in NOTES:
        notes = json.loads(path.read_text())
        size = {i["id"]: (i["file_name"], i["width"], i["height"]) for i in notes["images"]}
        for file, _, _ in size.values():
            photos[file] = {"things": [], "all": [], "faces": 0, "people": 0}
        for a in notes["annotations"]:
            file, W, H = size[a["image_id"]]
            x, y, w, h = a["bbox"]
            box = (x / W, y / H, (x + w) / W, (y + h) / H)
            if a["category_id"] == FACE:
                photos[file]["faces"] += 1
                continue
            photos[file]["people"] += a["category_id"] == PERSON
            photos[file]["all"].append(box)
            if not a.get("iscrowd") and big(box):
                photos[file]["things"].append((box, a["category_id"]))
    found = {"stock": guesses(STOCK, photos), "taught": guesses(sys.argv[1], photos)}

    def best(file, who, thing, mark):
        """The guess that fits this true thing best among those above the pass mark: (overlap, sureness, kind) or None."""
        fits = [(overlap(thing, b), p, k) for p, k, b in found[who][file] if p > mark]
        fits = [f for f in fits if f[0] >= 0.5]
        return max(fits) if fits else None

    def per_photo(who, mark):
        return sum(sum(p > mark and big(b) for p, _, b in found[who][f]) for f in photos) / len(photos)

    # the pass mark at which the taught finder draws as many sticker-size boxes a photo as the stock one does at 0.4
    target = per_photo("stock", 0.4)
    same = min((round(0.30 + 0.005 * n, 3) for n in range(40)), key=lambda m: abs(per_photo("taught", m) - target))
    print(f"{len(photos)} photos never learned from, {sum(len(p['things']) for p in photos.values())} true sticker-size things")
    print(f"stock at pass mark 0.4 draws {target:.2f} sticker-size boxes a photo; the taught finder draws as many ({per_photo('taught', same):.2f}) at pass mark {same}")

    groups = {
        "all things": lambda f, k: True,
        "in photos with a face": lambda f, k: photos[f]["faces"] > 0,
        "in photos with people but no face found": lambda f, k: photos[f]["faces"] == 0 and photos[f]["people"] > 0,
        "in photos with no person and no face": lambda f, k: photos[f]["faces"] == 0 and photos[f]["people"] == 0,
        "people": lambda f, k: k == PERSON,
        "animals": lambda f, k: k in ANIMALS,
        "other things": lambda f, k: k != PERSON and k not in ANIMALS,
    }
    print(f"\n{'':<42} {'things':>7} | {'stock':>6} {'taught':>7} {'change':>7} | {'taught, as many boxes':>22} {'change':>7} | {'only stock':>10} {'only taught':>11}")
    for name, belongs in groups.items():
        n = s = t = t2 = only_s = only_t = 0
        for f, p in photos.items():
            for thing, kind in p["things"]:
                if not belongs(f, kind):
                    continue
                a, b, c = best(f, "stock", thing, 0.4), best(f, "taught", thing, 0.4), best(f, "taught", thing, same)
                n += 1
                s += a is not None
                t += b is not None
                t2 += c is not None
                only_s += a is not None and c is None
                only_t += a is None and c is not None
        print(f"{name:<42} {n:>7} | {s / n:>6.1%} {t / n:>7.1%} {(t - s) / n * 100:>+7.1f} | {t2 / n:>22.1%} {(t2 - s) / n * 100:>+7.1f} | {only_s:>10} {only_t:>11}")
    print("(stock, taught: found at pass mark 0.4. 'As many boxes': the taught finder at the pass mark where it draws as many boxes as stock. Only stock / only taught: things one finds and the other does not, at as many boxes.)")

    # the things BOTH can box when asked for every guess (pass mark 0.05): how sure, right name, how good a fit
    rows = {"people": [], "animals": [], "other things": []}
    for f, p in photos.items():
        for thing, kind in p["things"]:
            a, b = best(f, "stock", thing, 0.05), best(f, "taught", thing, 0.05)
            if a and b:
                rows["people" if kind == PERSON else "animals" if kind in ANIMALS else "other things"].append((a, b, kind))
    print(f"\nThe things both finders box when every guess counts (pass mark 0.05):")
    print(f"{'':<14} {'things':>7} | {'sureness: stock':>16} {'taught':>7} {'change':>7} | {'right name: stock':>18} {'taught':>7} | {'fit of the box: stock':>22} {'taught':>7}")
    every = [r for group in rows.values() for r in group]
    for name, group in list(rows.items()) + [("all", every)]:
        sa, sb = np.mean([a[1] for a, b, k in group]), np.mean([b[1] for a, b, k in group])
        na, nb = np.mean([a[2] == k for a, b, k in group]), np.mean([b[2] == k for a, b, k in group])
        fa, fb = np.mean([a[0] for a, b, k in group]), np.mean([b[0] for a, b, k in group])
        print(f"{name:<14} {len(group):>7} | {sa:>16.3f} {sb:>7.3f} {sb - sa:>+7.3f} | {na:>18.1%} {nb:>7.1%} | {fa:>22.3f} {fb:>7.3f}")

    # boxes on nothing: sure guesses that fit no COCO thing at all (of any size), a photo
    print("\nBoxes on nothing (overlap under 0.3 with every thing COCO marked), a photo:")
    for who, mark in (("stock", 0.4), ("taught", 0.4), ("taught", same)):
        wrong = sum(sum(p > mark and big(b) and all(overlap(t, b) < 0.3 for t in photos[f]["all"]) for p, _, b in found[who][f]) for f in photos)
        print(f"   {who} at pass mark {mark}: {wrong / len(photos):.2f}")


if __name__ == "__main__":
    main()
