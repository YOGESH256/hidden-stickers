"""A larger set of held-back photos for choosing the best pass when teaching D-FINE nano.

    PYTHONPATH=. python scripts/diagnostics/dfine_lessons_split.py

The first teaching run chose its best pass on 213 held-back photos. That was too few: the pass
that looked nearly unharmed on them had lost as much as the others on the exam. This moves 787
more photos out of the lessons, so that 1,000 are held back and 8,278 are taught on.

Only photos from COCO's validation set are moved: D-FINE nano was first trained on COCO's training
set, so it has never seen these, while it has seen our 5,000 "extra" photos.

Reads data/dfine_faces/instances_train.json and instances_held.json (scripts/diagnostics/dfine_lessons.py)
and writes next to them: instances_train_b.json, instances_held_b.json, photos_train_b.txt, photos_held_b.txt.
"""
import json

import numpy as np

from cutout import data

HERE = data.ROOT / "data" / "dfine_faces"
MOVE = 787


def main() -> None:
    train, held = json.loads((HERE / "instances_train.json").read_text()), json.loads((HERE / "instances_held.json").read_text())
    source = dict(line.split("/")[::-1] for line in (HERE / "photos_train.txt").read_text().split())
    movable = sorted(image["id"] for image in train["images"] if source[image["file_name"]] == "val2017")
    moved = set(np.random.default_rng(0).choice(movable, MOVE, replace=False).tolist())
    sets = {
        "train_b": ([i for i in train["images"] if i["id"] not in moved], [a for a in train["annotations"] if a["image_id"] not in moved]),
        "held_b": (held["images"] + [i for i in train["images"] if i["id"] in moved], held["annotations"] + [a for a in train["annotations"] if a["image_id"] in moved]),
    }
    for name, (images, annotations) in sets.items():
        annotations = [{**a, "id": n} for n, a in enumerate(annotations, start=1)]  # every box its own number again
        (HERE / f"instances_{name}.json").write_text(json.dumps({"images": images, "annotations": annotations, "categories": train["categories"]}))
        (HERE / f"photos_{name}.txt").write_text("\n".join(f"{source.get(i['file_name'], 'val2017')}/{i['file_name']}" for i in images) + "\n")
        faces = [a for a in annotations if a["category_id"] == 80]
        print(f"{name}: {len(images)} photos, {len(annotations) - len(faces)} COCO boxes, {len(faces)} faces ({sum(min(a['bbox'][2], a['bbox'][3]) >= 48 for a in faces)} of 48 px or more)")
    a, b = {i["id"] for i in sets["train_b"][0]}, {i["id"] for i in sets["held_b"][0]}
    exam = {i["id"] for i in json.loads((HERE / "instances_val.json").read_text())["images"]}
    print(f"photos in both: {len(a & b)} | held-back photos in the exam: {len(b & exam)} | taught photos in the exam: {len(a & exam)}")


if __name__ == "__main__":
    main()
