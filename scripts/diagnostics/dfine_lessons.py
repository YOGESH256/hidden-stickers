"""Lesson files for teaching D-FINE nano a new kind, "face", in the form its official training code reads (COCO format).

    PYTHONPATH=. python scripts/diagnostics/dfine_lessons.py

Written to data/dfine_faces/ (not kept in git):

    instances_train.json   the 9,065 photos our own finder learned from: every box COCO's annotators drew on them
                           (all 80 kinds, small things too, as D-FINE nano was first taught), and YuNet's face boxes as kind 80
    instances_val.json     the same for the 500 exam photos, which no finder of ours has learned from
    instances_val80.json   the exam photos without the faces: for checking that a widened finder still scores what it scored
    instances_valface.json the exam photos with only the faces: how well faces are found, on their own
    instances_held.json    the 213 photos held back from our own finder's lessons: the training code marks every pass
                           on these and keeps the best, so the exam photos are not used for choosing
    photos_train.txt, photos_val.txt, photos_held.txt   where each photo comes from ("val2017/000000000139.jpg"), for laying out the folders
    check.jpg              20 of the training photos with their boxes drawn on, to look at

The kinds are numbered 0 to 80, COCO's 80 in COCO's own order and then "face": the official code is told
not to renumber them (remap_mscoco_category: False), so the numbers in these files are the ones it learns.
Faces narrower than 20 pixels are left out: a finder shown the photo at 640 pixels cannot do much with them,
and no sticker is made from a face that small.
"""
import json

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import faces as face_tools  # noqa: E402  (YuNet)
from cutout import boxed, data  # noqa: E402
from finder import own  # noqa: E402
from finder.train_own import HELD_BACK, MORE_LIST, listing  # noqa: E402

OUT = data.ROOT / "data" / "dfine_faces"
FACE, MIN_FACE, YUNET_MARK = 80, 20, 0.7


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    split = listing()
    train = [item["file"] for item in split["train"]]
    order = np.random.default_rng(0).permutation(len(train))  # the same split as finder/train_own.py: the first 213 stay held back
    n_held = max(1, int(len(order) * HELD_BACK))
    wanted = {"train": [("val2017", train[i]) for i in sorted(order[n_held:].tolist())] + [("train2017", item["file"]) for item in json.loads(MORE_LIST.read_text())],
              "val": [("val2017", item["file"]) for item in split["exam"]],
              "held": [("val2017", train[i]) for i in sorted(order[:n_held].tolist())]}
    notes = {}
    for folder, name in (("val2017", "instances_val2017.json"), ("train2017", "instances_train2017.json")):
        print(f"reading {name}...", flush=True)
        with (boxed.COCO / "annotations" / name).open() as f:
            notes[folder] = json.load(f)
    kinds = sorted(notes["val2017"]["categories"], key=lambda c: c["id"])
    number = {c["id"]: n for n, c in enumerate(kinds)}
    categories = [{"id": n, "name": own.KINDS[n]} for n in range(FACE)] + [{"id": FACE, "name": "face"}]
    yunet = ort.InferenceSession(str(face_tools.YUNET), providers=["CPUExecutionProvider"])
    for name, photos in wanted.items():
        images, annotations, face_widths = [], [], []
        by_file = {folder: {p["file_name"]: p for p in notes[folder]["images"]} for folder in notes}
        chosen = {folder: {by_file[folder][file]["id"] for f, file in photos if f == folder} for folder in notes}
        boxes_of: dict[tuple, list] = {}
        for folder in notes:
            for note in notes[folder]["annotations"]:
                if note["image_id"] in chosen[folder]:
                    boxes_of.setdefault((folder, note["image_id"]), []).append(note)
        for count, (folder, file) in enumerate(photos, start=1):
            info = by_file[folder][file]
            images.append({"id": info["id"], "file_name": file, "width": info["width"], "height": info["height"]})
            for note in boxes_of.get((folder, info["id"]), []):
                x, y, w, h = note["bbox"]
                if w >= 1 and h >= 1:
                    annotations.append({"id": len(annotations) + 1, "image_id": info["id"], "category_id": number[note["category_id"]], "bbox": [x, y, w, h], "area": note["area"], "iscrowd": note["iscrowd"]})
            with Image.open(boxed.COCO / folder / file) as opened:
                image = opened.convert("RGB")
            W, H = image.size
            for _, (l, t, r, b) in face_tools.yunet_faces(yunet, image, YUNET_MARK):
                l, t, r, b = max(0.0, l * W), max(0.0, t * H), min(float(W), r * W), min(float(H), b * H)
                if min(r - l, b - t) >= MIN_FACE:
                    annotations.append({"id": len(annotations) + 1, "image_id": info["id"], "category_id": FACE, "bbox": [round(l, 1), round(t, 1), round(r - l, 1), round(b - t, 1)], "area": round((r - l) * (b - t), 1), "iscrowd": 0})
                    face_widths.append(min(r - l, b - t))
            if count % 2000 == 0:
                print(f"  {name}: {count}/{len(photos)}", flush=True)
        (OUT / f"instances_{name}.json").write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
        (OUT / f"photos_{name}.txt").write_text("\n".join(f"{folder}/{file}" for folder, file in photos) + "\n")
        if name == "val":
            (OUT / "instances_val80.json").write_text(json.dumps({"images": images, "annotations": [a for a in annotations if a["category_id"] != FACE], "categories": categories[:FACE]}))
            (OUT / "instances_valface.json").write_text(json.dumps({"images": images, "annotations": [a for a in annotations if a["category_id"] == FACE], "categories": categories[FACE:]}))
        faces = [a for a in annotations if a["category_id"] == FACE]
        widths = np.array(face_widths)
        print(f"{name}: {len(images)} photos | {len(annotations) - len(faces)} COCO boxes ({sum(a['iscrowd'] for a in annotations)} of them crowd blobs, which training skips) | "
              f"{len(faces)} faces on {len({a['image_id'] for a in faces})} photos (short side: {int((widths < 48).sum())} under 48 px, {int((widths >= 48).sum())} of 48 px or more)", flush=True)

    # 20 training photos with their boxes drawn on, to look at.
    made = json.loads((OUT / "instances_train.json").read_text())
    source = dict(line.split("/")[::-1] for line in (OUT / "photos_train.txt").read_text().split())
    with_faces = sorted({a["image_id"] for a in made["annotations"] if a["category_id"] == FACE})
    picks = set(np.random.default_rng(0).choice(with_faces, 20, replace=False).tolist())
    tiles = []
    for info in made["images"]:
        if info["id"] not in picks:
            continue
        with Image.open(boxed.COCO / source[info["file_name"]] / info["file_name"]) as opened:
            image = opened.convert("RGB")
        pen = ImageDraw.Draw(image)
        for a in made["annotations"]:
            if a["image_id"] == info["id"]:
                x, y, w, h = a["bbox"]
                face = a["category_id"] == FACE
                pen.rectangle((x, y, x + w, y + h), outline=(255, 40, 40) if face else (0, 220, 0), width=3 if face else 2)
                pen.text((x + 3, y + 2), made["categories"][a["category_id"]]["name"], fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
        image.thumbnail((400, 300))
        tile = Image.new("RGB", (400, 300), (30, 30, 30))
        tile.paste(image, ((400 - image.width) // 2, (300 - image.height) // 2))
        tiles.append(tile)
    sheet = Image.new("RGB", (400 * 5, 300 * 4))
    for n, tile in enumerate(tiles):
        sheet.paste(tile, (400 * (n % 5), 300 * (n // 5)))
    sheet.save(OUT / "check.jpg", quality=88)
    print(f"written to {OUT}: " + ", ".join(f"{p.name} ({p.stat().st_size / 1e6:.1f} MB)" for p in sorted(OUT.iterdir())))


if __name__ == "__main__":
    main()
