"""A D-FINE nano that was taught faces, against the stock one and against YuNet, on the 500 exam photos.

    PYTHONPATH=. python scripts/diagnostics/faces_finetuned.py runs/dfine_faces_run1/dfine_faces_pick.onnx

Both finders are run from their browser files, so what is marked is what the app would run.

  1. The 80 kinds. Has teaching it faces cost anything? "Found" exactly as for the stock finder
     (finder/exam_own.py's measure): the rule is no more than 1 point fewer at the pass mark 0.3.
  2. Faces. Against YuNet's boxes on the exam photos, WHICH YUNET DREW: a finder taught by YuNet can
     at best agree with it, so this measures agreement, not truth. And against the faces Florence-2
     drew on 100 photos with people, which YuNet had no part in.
"""
import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import faces as face_tools  # noqa: E402
from cutout import boxed, data  # noqa: E402
from finder import own  # noqa: E402
from finder.exam_own import show, tally  # noqa: E402
from finder.train_own import MIN_SHARE, MIN_SIDE, listing, overlap  # noqa: E402

FACE = 80
STOCK = data.ROOT / "site" / "models" / "dfine.onnx"
LESSONS = data.ROOT / "data" / "dfine_faces"
big = lambda b: (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE


def guesses(session, image: Image.Image) -> list[tuple]:
    """(sureness, kind, (left, top, right, bottom) as shares of the photo) for every guess, surest first."""
    x = (np.asarray(image.resize((640, 640), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    scores, boxes = session.run(["scores", "boxes"], {"picture": x})
    sure = 1 / (1 + np.exp(-scores[0]))
    out = [(float(p.max()), int(p.argmax()), (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))) for p, (cx, cy, w, h) in zip(sure, boxes[0])]
    return sorted(out, reverse=True)


def main() -> None:
    tuned_path = sys.argv[1]
    listed = listing()["exam"]
    truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]] for item in listed]
    notes = json.loads((LESSONS / "instances_valface.json").read_text())
    size = {image["id"]: (image["file_name"], image["width"], image["height"]) for image in notes["images"]}
    yunet_faces: dict[str, list] = {}
    for a in notes["annotations"]:
        file, W, H = size[a["image_id"]]
        x, y, w, h = a["bbox"]
        yunet_faces.setdefault(file, []).append(((x / W, y / H, (x + w) / W, (y + h) / H), min(w, h)))
    finders = {"stock D-FINE nano (in the app now)": ort.InferenceSession(str(STOCK), providers=["CPUExecutionProvider"]), "D-FINE nano taught faces": ort.InferenceSession(tuned_path, providers=["CPUExecutionProvider"])}
    seen = {name: [] for name in finders}
    for item in listed:
        with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
            image = opened.convert("RGB")
        for name, session in finders.items():
            seen[name].append(guesses(session, image))

    print(f"1. THE 80 KINDS: {len(listed)} exam photos, {sum(len(t) for t in truths)} true sticker-size things")
    found_at = {}
    for name, per_photo in seen.items():
        things = [[(p, b) for p, k, b in g if k != FACE and big(b)] for g in per_photo]
        at = tally([[b for p, b in g if p > 0.3] for g in things], truths)
        found_at[name] = at["found"]
        show(f"{name}, boxes it is at least 0.3 sure of", at)
        show(f"{name}, its 5 surest boxes a photo", tally([[b for _, b in g[:5]] for g in things], truths))
        at4 = tally([[b for p, b in g if p > 0.4] for g in things], truths)
        print(f"    (at the app's pass mark 0.4: found {at4['found']:.1%}, {at4['right']:.1%} of its boxes right, {at4['per photo']:.1f} boxes a photo)")
    stock, tuned = list(found_at.values())
    print(f"   RULE: no more than 1 point fewer than stock at 0.3. Stock {stock:.1%}, taught {tuned:.1%}, difference {(tuned - stock) * 100:+.1f} points: {'PASSED' if tuned >= stock - 0.01 else 'FAILED'}")

    print("\n2a. FACES against YuNet's boxes on the exam photos (YUNET DREW THIS TRUTH: agreement with YuNet, not accuracy)")
    every = sum(len(v) for v in yunet_faces.values())
    wide = sum(side >= 48 for v in yunet_faces.values() for _, side in v)
    for mark in (0.3, 0.4, 0.5):
        hit = hit_wide = drawn = on_face = 0
        for item, g in zip(listed, seen["D-FINE nano taught faces"]):
            mine = [b for p, k, b in g if k == FACE and p > mark]
            theirs = yunet_faces.get(item["file"], [])
            drawn += len(mine)
            on_face += sum(any(overlap(t, b) >= 0.5 for t, _ in theirs) for b in mine)
            for t, side in theirs:
                ok = any(overlap(t, b) >= 0.5 for b in mine)
                hit += ok
                hit_wide += ok and side >= 48
        print(f"   pass mark {mark}: {hit} of {every} of YuNet's faces boxed ({hit / every:.0%}); of the {wide} faces 48 px or wider: {hit_wide} ({hit_wide / wide:.0%}); {drawn} face boxes drawn, {on_face} on a YuNet face ({on_face / max(drawn, 1):.0%})")
    stock_faces = sum(k == FACE and p > 0.3 for g in seen["stock D-FINE nano (in the app now)"] for p, k, _ in g)
    print(f"   (the stock finder draws {stock_faces} face boxes: it has no such kind)")

    print("\n2b. FACES against Florence-2's boxes, on 100 exam photos with people (the same test as scripts/diagnostics/faces.py)")
    teacher = json.loads((boxed.COCO / "teacher_exam.json").read_text())
    people = [n for n, item in enumerate(listed) if any(own.KINDS[int(kind)] == "person" for *_, kind in item["boxes"])]
    picks = [people[i] for i in sorted(np.random.default_rng(0).choice(len(people), 100, replace=False).tolist())]
    yunet = ort.InferenceSession(str(face_tools.YUNET), providers=["CPUExecutionProvider"])
    rows = {"YuNet, pass mark 0.7 (in the app now)": [], "D-FINE nano taught faces, pass mark 0.4": [], "D-FINE nano taught faces, pass mark 0.3": []}
    florence = []
    for n in picks:
        with Image.open(boxed.COCO / "val2017" / listed[n]["file"]) as opened:
            image = opened.convert("RGB")
        florence.append((image.size, [tuple(f["box"]) for f in teacher.get(listed[n]["file"], []) if f["label"].lower() == "human face"]))
        rows["YuNet, pass mark 0.7 (in the app now)"].append([b for _, b in face_tools.yunet_faces(yunet, image, 0.7)])
        rows["D-FINE nano taught faces, pass mark 0.4"].append([b for p, k, b in seen["D-FINE nano taught faces"][n] if k == FACE and p > 0.4])
        rows["D-FINE nano taught faces, pass mark 0.3"].append([b for p, k, b in seen["D-FINE nano taught faces"][n] if k == FACE and p > 0.3])
    every = sum(len(f) for _, f in florence)
    wide = sum(min((f[2] - f[0]) * W, (f[3] - f[1]) * H) >= 48 for (W, H), fs in florence for f in fs)
    for name, found in rows.items():
        hit = hit_wide = usable = 0
        for ((W, H), faces), mine in zip(florence, found):
            usable += sum(min((b[2] - b[0]) * W, (b[3] - b[1]) * H) >= 41 for b in mine)
            for f in faces:
                ok = any(overlap(f, b) >= 0.5 or face_tools.same_face(f, b) for b in mine)
                hit += ok
                hit_wide += ok and min((f[2] - f[0]) * W, (f[3] - f[1]) * H) >= 48
        print(f"   {name:<42} {hit} of {every} faces, {hit_wide} of the {wide} that are 48 px or wider; {usable} boxes of a usable size drawn")


if __name__ == "__main__":
    main()
