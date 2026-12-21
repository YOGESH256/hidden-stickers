"""Lesson files for finding out WHY a D-FINE nano taught faces got worse at the 80 kinds.

    PYTHONPATH=. python scripts/diagnostics/dfine_lessons_why.py

Reads the files scripts/diagnostics/dfine_lessons.py wrote in data/dfine_faces/ and writes next to them:

    instances_train_nofaces.json   the first run's 9,065 lesson photos with the face boxes taken out: for a
                                   control run, the same training with nothing new to learn
    instances_unseen.json          the 500 exam photos and the 213 held-back photos together: 713 photos no
                                   run has learned from. Marking on all of them is steadier than on either set.
    instances_unseen80.json        the same without the faces
    photos_unseen.txt              where each of those photos comes from
"""
import json

from cutout import data

HERE = data.ROOT / "data" / "dfine_faces"
FACE = 80


def main() -> None:
    train = json.loads((HERE / "instances_train.json").read_text())
    kept = [a for a in train["annotations"] if a["category_id"] != FACE]
    (HERE / "instances_train_nofaces.json").write_text(json.dumps({**train, "annotations": kept}))
    print(f"train_nofaces: {len(train['images'])} photos, {len(kept)} COCO boxes, {len(train['annotations']) - len(kept)} face boxes taken out")
    val, held = (json.loads((HERE / f"instances_{name}.json").read_text()) for name in ("val", "held"))
    images = val["images"] + held["images"]
    if len({i["id"] for i in images}) != len(images):
        raise SystemExit("a photo is in both the exam and the held-back set")
    if {i["id"] for i in images} & {i["id"] for i in train["images"]}:
        raise SystemExit("an unseen photo is among the lesson photos")
    notes = [{**a, "id": n} for n, a in enumerate(val["annotations"] + held["annotations"], start=1)]
    (HERE / "instances_unseen.json").write_text(json.dumps({"images": images, "annotations": notes, "categories": val["categories"]}))
    plain = [a for a in notes if a["category_id"] != FACE]
    (HERE / "instances_unseen80.json").write_text(json.dumps({"images": images, "annotations": plain, "categories": val["categories"]}))
    (HERE / "photos_unseen.txt").write_text("\n".join(f"val2017/{i['file_name']}" for i in images) + "\n")
    print(f"unseen: {len(images)} photos, {len(plain)} COCO boxes, {len(notes) - len(plain)} faces | none of them among the lesson photos")


if __name__ == "__main__":
    main()
