"""D-FINE nano has no faces. Two stopgaps, on 100 exam photos with people in them.

    PYTHONPATH=. python scripts/diagnostics/faces.py

  (a) YuNet, a small ready-made face finder (OpenCV's, 0.23 MB, MIT licence). Get it once:
      curl -L -o runs/dfine_test/face/face_detection_yunet_2023mar.onnx \\
        https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
  (b) our own finder with ONE look at the whole photo, used for its face boxes only.
  For scale: our own finder as the app runs it today (five looks, pass mark 0.2).

The "true" faces are the boxes our teacher Florence-2 drew on these photos
(data/coco/teacher_exam.json): no person has labelled faces for us. So a face
Florence-2 missed counts against a finder that sees it ("boxes right" is a floor).

A face counts as found in two ways, because the three draw a face box differently
(YuNet tight round the face, Florence-2 and ours looser): the boxes overlap by half
or more, or each box holds the other's centre.
"""
import json
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from cutout import boxed, data
from finder import own
from finder.train_own import listing, overlap

YUNET = data.ROOT / "runs" / "dfine_test" / "face" / "face_detection_yunet_2023mar.onnx"
SIDE = 640
HEAD_MIN_SIDE = 48  # pipeline/run.py: a face narrower than this is too small to make a head sticker from


def yunet_faces(session: ort.InferenceSession, image: Image.Image, least: float) -> list[tuple]:
    """[(sureness, (left, top, right, bottom) as shares of the photo)]. The photo is fitted into 640 x 640 without stretching."""
    scale = SIDE / max(image.size)
    w, h = round(image.width * scale), round(image.height * scale)
    page = np.zeros((SIDE, SIDE, 3), dtype=np.float32)
    page[:h, :w] = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)[:, :, ::-1]  # blue-green-red, 0..255
    out = dict(zip([o.name for o in session.get_outputs()], session.run(None, {"input": page.transpose(2, 0, 1)[None]})))
    found = []
    for stride in (8, 16, 32):
        cells = SIDE // stride
        sure = np.sqrt(np.clip(out[f"cls_{stride}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{stride}"][0, :, 0], 0, 1))
        for i in np.where(sure > least)[0]:
            row, col = divmod(int(i), cells)
            dx, dy, dw, dh = out[f"bbox_{stride}"][0, i]
            cx, cy, bw, bh = (col + dx) * stride, (row + dy) * stride, np.exp(dw) * stride, np.exp(dh) * stride
            found.append((float(sure[i]), (float((cx - bw / 2) / w), float((cy - bh / 2) / h), float((cx + bw / 2) / w), float((cy + bh / 2) / h))))
    kept = []
    for f in sorted(found, reverse=True):  # of boxes on the same face, the surest
        if all(overlap(f[1], k[1]) < 0.3 for k in kept):
            kept.append(f)
    return kept


def ours(model, image: Image.Image, dev, **how) -> list[tuple]:
    return [(f["sure"], (f["box"][0] / image.width, f["box"][1] / image.height, f["box"][2] / image.width, f["box"][3] / image.height)) for f in own.find(model, image, dev, **how) if f["label"] == "face"]


def same_face(a: tuple, b: tuple) -> bool:
    inside = lambda box, other: box[0] <= (other[0] + other[2]) / 2 <= box[2] and box[1] <= (other[1] + other[3]) / 2 <= box[3]
    return inside(a, b) and inside(b, a)


def main() -> None:
    dev = data.device()
    teacher = json.loads((boxed.COCO / "teacher_exam.json").read_text())
    listed = [item for item in listing()["exam"] if any(own.KINDS[int(kind)] == "person" for *_, kind in item["boxes"])]
    picks = sorted(np.random.default_rng(0).choice(len(listed), 100, replace=False).tolist())
    photos = []
    for n in picks:
        with Image.open(boxed.COCO / "val2017" / listed[n]["file"]) as opened:
            image = opened.convert("RGB")
        faces = [tuple(f["box"]) for f in teacher.get(listed[n]["file"], []) if f["label"].lower() == "human face"]
        photos.append((image, faces))
    every = sum(len(f) for _, f in photos)
    large = sum(min((f[2] - f[0]) * im.width, (f[3] - f[1]) * im.height) >= HEAD_MIN_SIDE for im, fs in photos for f in fs)
    print(f"{len(listing()['exam'])} exam photos, {len(listed)} with a sticker-size person; 100 picked (numpy.random.default_rng(0)).")
    print(f"Florence-2 drew {every} faces on them, {large} of them {HEAD_MIN_SIDE} px or wider (big enough for a head sticker); photos with a face: {sum(bool(f) for _, f in photos)}")

    session = ort.InferenceSession(str(YUNET), providers=["CPUExecutionProvider"])
    model = own.load(own.DEFAULT, dev)
    ways = [(f"(a) YuNet, pass mark {mark}", lambda im, mark=mark: yunet_faces(session, im, mark)) for mark in (0.9, 0.7, 0.5)]
    ways += [(f"(b) our finder, ONE look, pass mark {mark}", lambda im, mark=mark: ours(model, im, dev, pass_mark=mark)) for mark in (0.3, 0.2)]
    ways += [("    our finder as the app today (5 looks, 0.2)", lambda im: ours(model, im, dev, pass_mark=own.GENEROUS_MARK, pieces=True))]
    near = HEAD_MIN_SIDE * 0.85  # a face box may come out a little small: see the 96 px filter
    print(f"\n{'':<46}{'faces found':>30}{'of the 48 px+ faces':>22}{'all boxes':>11}{'boxes 41 px+':>14}{'of those on a Florence face':>29}{'ms a photo':>12}")
    for name, find in ways:
        hit = hit_centre = hit_large = boxes = usable = right = 0
        started = time.perf_counter()
        found_all = [[b for _, b in find(im)] for im, _ in photos]
        spent = (time.perf_counter() - started) / len(photos) * 1000
        for (im, faces), found in zip(photos, found_all):
            boxes += len(found)
            wide = [g for g in found if min((g[2] - g[0]) * im.width, (g[3] - g[1]) * im.height) >= near]
            usable += len(wide)
            right += sum(any(overlap(f, g) >= 0.5 or same_face(f, g) for f in faces) for g in wide)
            for f in faces:
                by_overlap, by_centre = any(overlap(f, g) >= 0.5 for g in found), any(same_face(f, g) for g in found)
                hit += by_overlap
                hit_centre += by_overlap or by_centre
                if min((f[2] - f[0]) * im.width, (f[3] - f[1]) * im.height) >= HEAD_MIN_SIDE:
                    hit_large += by_overlap or by_centre
        print(f"{name:<46}{f'{hit_centre} of {every} ({hit} by overlap alone)':>30}{f'{hit_large} of {large}':>22}{boxes:>11}{usable:>14}{f'{right} ({right / max(usable, 1):.0%})':>29}{spent:>12.0f}")
    print("(only a face box about 48 px or wider can become a head sticker, so 'boxes 41 px+' are the ones the app would use.)")
    print("(ms a photo is on this Mac in Python: YuNet on one processor core set, our finder on the graphics chip. Browser times are measured apart.)")


if __name__ == "__main__":
    main()
