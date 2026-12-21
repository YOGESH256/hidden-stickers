"""Is a taught finder worse at the 80 kinds, or only less sure of itself?

    PYTHONPATH=. python scripts/diagnostics/same_budget.py runs/dfine_faces_run1/dfine_faces_pick.onnx

A pass mark is a cut on sureness. If teaching made the finder a little less sure of everything, the
same pass mark lets fewer boxes through and fewer things are found, although the finder can still
find them. So this compares the two finders at the SAME NUMBER OF BOXES A PHOTO, not at the same
pass mark: the stock finder at its pass mark, and the taught one at whatever pass mark gives it as
many boxes. Faces are left out on both sides. 500 exam photos, sticker-size things, as finder/exam_own.py.
"""
import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

from cutout import boxed, data
from finder.exam_own import tally
from finder.train_own import MIN_SHARE, MIN_SIDE, listing

FACE = 80
STOCK = data.ROOT / "site" / "models" / "dfine.onnx"
big = lambda b: (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE


def guesses(path, listed) -> list[list[tuple]]:
    """Per photo: (sureness, box) of every sticker-size guess that is not a face and is at least 0.15 sure."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = []
    for item in listed:
        with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
            x = (np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        scores, boxes = session.run(["scores", "boxes"], {"picture": x})
        sure = 1 / (1 + np.exp(-scores[0]))
        mine = [(float(p.max()), (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))) for p, (cx, cy, w, h) in zip(sure, boxes[0]) if p.max() > 0.15 and int(p.argmax()) != FACE]
        out.append([(p, b) for p, b in mine if big(b)])
    return out


def at(per_photo, truths, mark) -> dict:
    return tally([[b for p, b in g if p > mark] for g in per_photo], truths)


def main() -> None:
    listed = listing()["exam"]
    truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]] for item in listed]
    stock, taught = guesses(STOCK, listed), guesses(sys.argv[1], listed)
    marks = [round(0.20 + 0.01 * n, 2) for n in range(36)]
    curve = {m: at(taught, truths, m) for m in marks}
    print(f"{'stock pass mark':>16} {'boxes a photo':>14} {'found':>7} {'right':>7}   |   {'taught: pass mark for as many boxes':>36} {'boxes a photo':>14} {'found':>7} {'right':>7} {'found, change':>14}")
    for mark in (0.5, 0.45, 0.4, 0.35, 0.3, 0.25):
        s = at(stock, truths, mark)
        match = min(marks, key=lambda m: abs(curve[m]["per photo"] - s["per photo"]))
        t = curve[match]
        print(f"{mark:>16} {s['per photo']:>14.2f} {s['found']:>7.1%} {s['right']:>7.1%}   |   {match:>36} {t['per photo']:>14.2f} {t['found']:>7.1%} {t['right']:>7.1%} {(t['found'] - s['found']) * 100:>+13.1f}")
    print("\nthe same pass mark on both, for comparison:")
    for mark in (0.4, 0.3):
        s, t = at(stock, truths, mark), curve[mark]
        print(f"   pass mark {mark}: stock {s['per photo']:.2f} boxes, found {s['found']:.1%} | taught {t['per photo']:.2f} boxes, found {t['found']:.1%} ({(t['found'] - s['found']) * 100:+.1f})")
    both = [(ps, pt) for gs, gt in zip(stock, taught) for ps, bs in gs for pt, bt in gt if max(0.0, min(bs[2], bt[2]) - max(bs[0], bt[0])) * max(0.0, min(bs[3], bt[3]) - max(bs[1], bt[1])) / ((bs[2] - bs[0]) * (bs[3] - bs[1]) + (bt[2] - bt[0]) * (bt[3] - bt[1]) - max(0.0, min(bs[2], bt[2]) - max(bs[0], bt[0])) * max(0.0, min(bs[3], bt[3]) - max(bs[1], bt[1]))) >= 0.9 and ps > 0.3]
    shift = np.array([pt - ps for ps, pt in both])
    print(f"\nthe same box drawn by both (overlap 0.9 or more, stock at least 0.3 sure): {len(both)} boxes; the taught finder's sureness is on average {shift.mean():+.3f} against stock's (middle value {np.median(shift):+.3f})")


if __name__ == "__main__":
    main()
