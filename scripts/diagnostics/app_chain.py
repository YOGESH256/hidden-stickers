"""The whole app, as the browser runs it, on the 500 exam photos: find, cut, judge, remove repeats, pick the gold row.

    PYTHONPATH=. python scripts/diagnostics/app_chain.py
    PYTHONPATH=. python scripts/diagnostics/app_chain.py TAUGHT.onnx    # the app now, against a D-FINE nano taught faces, used alone

scripts/diagnostics/where_weak.py stops after cutting: it counts every sticker that
could be made. The app goes on. The judge scores each sticker, stickers that show
nearly the same part of the photo are reduced to one, and the best few become the
gold row. This script measures what is left after those steps, for the live app and
for the test copy with D-FINE nano as the finder, and tries three changes:

  1. D-FINE nano's pass mark: 0.3, 0.4, 0.5
  2. of two repeats, keep the one with the higher (judge score x finder's sureness),
     and not simply the higher judge score
  3. drop a box that lies mostly inside a surer box of the same kind

The judge is the app's own file (site/models/judge.onnx), fed as site/app.js feeds it.
Faces: head stickers are made as in the app (from YuNet's boxes for D-FINE nano, from
our own finder's for the live app) but are left out of the counts below, because COCO
has no true faces to mark them against.

Per row:
  shown         stickers on the sheet per photo (gold row plus "show more")
  good          of the 999 real things, how many have a sticker that fits them (overlap 0.5 or more)
  junk          of the stickers, how many fit no real thing (overlap under 0.25 with every thing)
  gold ...      the same three for the gold row alone
  thrown away   things for which a fitting sticker was made, and then removed as a repeat of a worse one
"""
import hashlib
import sys

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import DFineForObjectDetection

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import faces as face_tools  # noqa: E402  (YuNet)
from cutout import data  # noqa: E402
from cutout.predict import cut_out_boxed  # noqa: E402
from finder import own  # noqa: E402
from judge import measure  # noqa: E402
from judge.distil import small_picture  # noqa: E402
from pipeline import run as chain  # noqa: E402
from sticker.make import finish  # noqa: E402

KEEP_SCORE, GOLD_MOST, GOLD_SURE = 0.5, 3, 0.7  # site/app.js
INSIDE = 0.7  # change 3: "mostly inside" = this share of the box's area lies in the surer box
YUNET_MARK = 0.7

truth = measure.read_truth("exam")
models = measure.load_chain()
dev = models.dev
judge = ort.InferenceSession(str(data.ROOT / "site" / "models" / "judge.onnx"), providers=["CPUExecutionProvider"])
yunet = ort.InferenceSession(str(face_tools.YUNET), providers=["CPUExecutionProvider"])
dfine = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(dev).eval()
iou = lambda a, b: float((a & b).sum()) / max(float((a | b).sum()), 1.0)
# A D-FINE nano that was taught an 81st kind, "face" (colab/dfine_faces_train.ipynb), as the file a browser would run.
TAUGHT = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]) if len(sys.argv) > 1 else None
FACE_KIND, TAUGHT_FACE_MARKS = 80, (0.4, 0.3)


def taught_found(photo: Image.Image, face_mark: float) -> list[dict]:
    """Things and faces from the one finder: no YuNet."""
    W, H = photo.size
    x = (np.asarray(photo.resize((640, 640), Image.Resampling.BILINEAR)).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    scores, boxes = TAUGHT.run(["scores", "boxes"], {"picture": x})
    found = []
    for p, (cx, cy, w, h) in zip(1 / (1 + np.exp(-scores[0])), boxes[0]):
        kind, sure = int(p.argmax()), float(p.max())
        if sure > (face_mark if kind == FACE_KIND else 0.3):
            found.append({"box": (max(0, round((cx - w / 2) * W)), max(0, round((cy - h / 2) * H)), min(W, round((cx + w / 2) * W)), min(H, round((cy + h / 2) * H))),
                          "label": "face" if kind == FACE_KIND else own.KINDS[kind], "sure": sure})
    return found


def score_of(sticker: Image.Image) -> float:
    rgb = (small_picture(sticker).astype(np.float32) / 255 - 0.5) / 0.25
    x = np.concatenate([rgb.transpose(2, 0, 1), np.full((1, 256, 256), 2.0, np.float32)])[None]
    return float(1 / (1 + np.exp(-judge.run(["score"], {"picture": x})[0][0])))


@torch.no_grad()
def dfine_found(photo: Image.Image) -> list[dict]:
    W, H = photo.size
    x = torch.from_numpy(np.asarray(photo.resize((640, 640), Image.Resampling.BILINEAR))).to(dev).permute(2, 0, 1)[None].float() / 255
    out = dfine(pixel_values=x)
    sure, kind = out.logits[0].sigmoid().max(dim=-1)
    found = [{"box": (max(0, round((cx - w / 2) * W)), max(0, round((cy - h / 2) * H)), min(W, round((cx + w / 2) * W)), min(H, round((cy + h / 2) * H))), "label": own.KINDS[k], "sure": p}
             for p, k, (cx, cy, w, h) in zip(sure.tolist(), kind.tolist(), out.pred_boxes[0].tolist()) if p > 0.3]
    for p, (l, t, r, b) in face_tools.yunet_faces(yunet, photo, YUNET_MARK):
        found.append({"box": (max(0, round(l * W)), max(0, round(t * H)), min(W, round(r * W)), min(H, round(b * H))), "label": "face", "sure": p})
    return found


def not_inside(found: list[dict]) -> list[dict]:
    """Change 3: without the boxes that lie mostly inside a surer box of the same kind."""
    kept = []
    for f in sorted(found, key=lambda f: f["sure"], reverse=True):
        mine = max(chain.area(f["box"]), 1)
        inside = lambda k: chain.area((max(f["box"][0], k["box"][0]), max(f["box"][1], k["box"][1]), min(f["box"][2], k["box"][2]), min(f["box"][3], k["box"][3]))) / mine
        if f["label"] == "face" or not any(k["label"] == f["label"] and inside(k) >= INSIDE for k in kept):
            kept.append(f)
    return kept


class Photo:
    """One photo and everything worked out for it so far: a cut-out, a sticker and a judge's score are made once per box."""

    def __init__(self, photo: Image.Image):
        self.photo, self.made, self.scores = photo, {}, {}

    def scored(self, sticker: Image.Image) -> float:
        key = hashlib.md5(sticker.tobytes()).digest()
        if key not in self.scores:
            self.scores[key] = score_of(sticker)
        return self.scores[key]

    def sticker_for(self, region: dict):
        key = tuple(region["box"])
        if key not in self.made:
            frame = chain.with_room(region["box"], *self.photo.size)
            cut = cut_out_boxed(models.cutter, models.size, self.photo, region["box"], frame, dev)
            self.made[key] = None
            if float(np.asarray(cut.getchannel("A")).mean()) / 255 >= chain.MIN_SUBJECT:
                try:
                    sticker = finish(cut)
                    self.made[key] = (frame, cut, chain.ground(cut, frame, self.photo.size), sticker)
                except ValueError:
                    pass
        if self.made[key] is None:
            return None
        frame, cut, ground, sticker = self.made[key]
        return chain.Candidate(region["label"], region["box"], self.photo.crop(frame), cut, ground, sticker, score=self.scored(sticker), sure=region["sure"])

    def candidates(self, found: list[dict]) -> list:
        """As pipeline.run.candidates and site/app.js: things cut out, heads trimmed from their person's cut-out."""
        W, H = self.photo.size
        faces = [f for f in found if f["label"] in chain.FACES]
        results = [c for c in (self.sticker_for(r) for r in chain.filter_regions([f for f in found if f["label"] not in chain.FACES], W, H)) if c]
        people, ownerless, used = [c for c in results if c.label in chain.PEOPLE], [], []
        for face in sorted(faces, key=lambda f: f["sure"], reverse=True):
            if any(chain.overlap(face["box"], other) >= 0.5 for other in used):
                continue
            used.append(face["box"])
            head = chain.head(self.photo, face, people)
            if head is not None:
                head.score = self.scored(head.sticker)
                results.append(head)
            else:
                ownerless.append(face)
        return results + [c for c in (self.sticker_for(r) for r in chain.filter_regions(ownerless, W, H)) if c]


def sheet(candidates: list, both: bool) -> tuple[list, list]:
    """Repeats removed (the better one stays), then best first with the gold row marked: (shown, gold)."""
    key = (lambda c: c.score * c.sure) if both else (lambda c: c.score)
    unique = []
    for c in sorted(candidates, key=key, reverse=True):
        if not any((c.ground & o.ground).sum() / max((c.ground | o.ground).sum(), 1) >= chain.SAME_STICKER for o in unique):
            unique.append(c)
    unique.sort(key=lambda c: c.score, reverse=True)
    gold = []
    for c in unique:
        if c.score >= KEEP_SCORE and (len(gold) < GOLD_MOST or c.score >= GOLD_SURE):
            gold.append(c)
    return unique, gold


VARIANTS = [("LIVE APP today: our finder, five looks", "ours", None, False, False)]
for mark in (0.3, 0.4, 0.5):
    VARIANTS += [(f"D-FINE nano, pass mark {mark}", "dfine", mark, False, False),
                 (f"D-FINE nano, pass mark {mark} + change 2 (judge x sureness)", "dfine", mark, True, False),
                 (f"D-FINE nano, pass mark {mark} + change 3 (no box inside a surer one)", "dfine", mark, False, True),
                 (f"D-FINE nano, pass mark {mark} + changes 2 and 3", "dfine", mark, True, True)]
if TAUGHT is not None:  # the app as it is now, and the taught finder alone with the same settings
    VARIANTS = [("THE APP NOW: D-FINE nano (0.4) + YuNet", "dfine", 0.4, True, True)]
    VARIANTS += [(f"D-FINE nano taught faces, ALONE (things 0.4, faces {mark})", f"taught{mark}", 0.4, True, True) for mark in TAUGHT_FACE_MARKS]
tally = {name: dict(shown=0, good=0, junk=0, gold=0, gold_good=0, gold_junk=0, thrown=0, faces=0, gold_faces=0) for name, *_ in VARIANTS}
things_all = photos = 0

for path in measure.photo_lists()["exam"]:
    entry = truth.get(path.name)
    if entry is None:
        continue
    photo = measure.open_photo(path)
    if photo.size != (entry["width"], entry["height"]):
        continue
    W, H = photo.size
    things = []
    for t in entry["things"]:
        if t["crowd"]:
            continue
        page = measure.sheet(t["shape"], W, H)
        if not page.any():
            continue
        ys, xs = np.where(page)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if min(box[2] - box[0], box[3] - box[1]) >= chain.MIN_SIDE and (box[2] - box[0]) * (box[3] - box[1]) >= chain.MIN_SHARE * W * H:
            things.append(page)
    photos += 1
    things_all += len(things)
    found = {"ours": own.find(models.own_finder, photo, dev, own.GENEROUS_MARK, pieces=True) if TAUGHT is None else [], "dfine": dfine_found(photo)}
    if TAUGHT is not None:
        found.update({f"taught{mark}": taught_found(photo, mark) for mark in TAUGHT_FACE_MARKS})
    work = {name: Photo(photo) for name in found}
    masks = {}

    def mask(c):
        if id(c.sticker) not in masks:
            masks[id(c.sticker)] = measure.shown(c, photo.size)
        return masks[id(c.sticker)]

    for name, finder, mark, both, inside in VARIANTS:
        boxes = [f for f in found[finder] if mark is None or f["label"] == "face" or f["sure"] > mark]
        if inside:
            boxes = not_inside(boxes)
        made = work[finder].candidates(boxes)
        shown, gold = sheet(made, both)
        row = tally[name]
        plain = lambda group: [c for c in group if c.label != "face"]
        fits = lambda group: [max((iou(mask(c), page) for c in plain(group)), default=0.0) for page in things]
        row["shown"] += len(plain(shown)); row["gold"] += len(plain(gold))
        row["faces"] += len(shown) - len(plain(shown)); row["gold_faces"] += len(gold) - len(plain(gold))
        before, after, golden = fits(made), fits(shown), fits(gold)
        row["good"] += sum(v >= 0.5 for v in after); row["gold_good"] += sum(v >= 0.5 for v in golden)
        row["thrown"] += sum(b >= 0.5 and a < 0.5 for b, a in zip(before, after))
        for group, key in ((shown, "junk"), (gold, "gold_junk")):
            row[key] += sum(max((iou(mask(c), page) for page in things), default=0.0) < 0.25 for c in plain(group))
    if photos % 100 == 0:
        print(f"  {photos} photos...", flush=True)

print(f"{photos} exam photos, {things_all} sticker-size things. Head stickers are counted apart (last two columns).")
print(f"{'':<68}{'shown':>7}{'good':>7}{'junk':>7}   |{'gold':>6}{'good':>7}{'junk':>7}   |{'thrown away':>12}   |{'heads':>7}{'in gold':>9}")
for name, *_ in VARIANTS:
    r = tally[name]
    print(f"{name:<68}{r['shown'] / photos:>7.1f}{r['good'] / things_all:>7.1%}{r['junk'] / max(r['shown'], 1):>7.1%}   |{r['gold'] / photos:>6.1f}{r['gold_good'] / things_all:>7.1%}{r['gold_junk'] / max(r['gold'], 1):>7.1%}   |"
          f"{r['thrown']:>12}   |{r['faces'] / photos:>7.2f}{r['gold_faces'] / photos:>9.2f}")
print("shown and gold are stickers per photo; good is a share of the things; junk a share of those stickers; thrown away is a count of things.")
