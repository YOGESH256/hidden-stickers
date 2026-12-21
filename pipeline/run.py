"""One photo in, several stickers out: the whole chain in one command.

    python -m pipeline.run party.jpg
    python -m pipeline.run party.jpg --out-dir my_stickers/ --captions
    python -m pipeline.run party.jpg --sam             # cut out with ready-made SAM instead
    python -m pipeline.run party.jpg --ready-finder    # find as the browser app does: D-FINE nano taught faces

What happens, in order:

1. Find    Florence-2 draws a box around each thing it recognises.
2. Filter  Tiny boxes and near-copies of another box are dropped.
3. Cut out Our own box-aware U-Net (cutout/train_boxed.py) is shown each box
           and keeps only the thing that box was drawn for.
           (With --sam, the ready-made SAM model does the cutting, and ours
           only steps in where SAM is unsure of its shape.)
4. Judge   Our scoring model rates each result; weak ones are dropped.
           (Only once a judge has been trained: see judge/train.py.)
5. Caption Off unless asked for with --captions: SmolVLM writes a few words
           under the sticker. (Its captions are plain, so they are optional.)
           An emoji tag is always picked, from the name Florence-2 gave.
6. Finish  White outline, 512 x 512, WebP under 100 KB.

Saves one .webp per sticker and `sheet.png`, a single picture showing all of
them next to the photo with the boxes drawn on, to judge by eye.
"""

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from cutout import data
from cutout.predict import cut_out, cut_out_boxed, load_model, takes_box
from finder import find as finder
from sticker.make import SIZE, finish, tidy, to_webp

TASK = "<OD>"  # Florence-2's "name the objects" task
LONGEST = 2048  # bigger photos are shrunk to this; a sticker is only 512 wide
MIN_SHARE = 0.008  # a box must cover at least this share of the photo
MIN_SIDE = 96  # ... and be at least this many pixels on its short side
# The two limits above are meant for the thing. A finder's box often comes out a little
# smaller than the thing it is drawn round, and a thing just over the limit was then thrown
# away before the cutter ever saw it (53 of 999 things in the exam photos). So a box may
# fall this far short of the limits and still be kept.
BOX_SLACK = 0.85
SAME_BOX = 0.7  # two boxes overlapping this much count as the same thing
ROOM = 0.08  # extra space kept around a box, as a share of its size
MIN_SURE = 0.6  # SAM must be at least this sure of a shape
MIN_FIRM = 0.8  # ... and this firm inside it, or our own model does the box
MIN_SUBJECT = 0.05  # skip a crop where less than this share is kept
KEEP_SCORE = 0.5  # the judge's pass mark, 0.0 to 1.0
SAME_STICKER = 0.6  # two stickers covering this much of the same ground are one

# Head stickers. Our cut-out model is good at whole people and poor at a face on its
# own, which it was never taught. So a face is not cut out afresh: the cut-out of the
# person it belongs to is trimmed to the head, and the face box only says where that is.
FACES = ("face", "human face")
PEOPLE = ("person", "man", "woman", "boy", "girl")
HEAD_GROW = (0.45, 0.55, 0.45, 0.45)  # the face box grown left, up, right, down (shares of its size): hair, ears, neck
HEAD_COVER = 0.6  # the person's cut-out must fill this much of the face box to be that face's owner
HEAD_MIN_SIDE = 48  # a face narrower than this is too small to blow up into a sticker

# Our own cutter: the newest that has been trained. Box-aware and used to our finder's
# loose boxes (train_boxed.py --wobble), else box-aware, else the plain one.
WOBBLE = data.ROOT / "runs" / "boxed_128_wobble" / "best.pt"
BOXED = WOBBLE if WOBBLE.exists() else data.ROOT / "runs" / "boxed_128" / "best.pt"
CUTTER = BOXED if BOXED.exists() else data.ROOT / "runs" / "mix_128" / "best.pt"
JUDGE = data.ROOT / "runs" / "judge" / "judge.pt"


@dataclass
class Models:
    """Everything loaded once and reused for every photo."""

    dev: torch.device
    florence: Any
    processor: Any
    cutter: Any = None  # our own U-Net: does the cutting
    tracer: Any = None  # shape.trace.Tracer (SAM): cuts instead when present, ours as its backup
    size: int = 0  # the photo size our U-Net was trained at
    own_finder: Any = None  # finder.own.Finder: finds things instead of Florence-2 when present
    generous: bool = False  # our own finder proposes many more boxes (finder.own.GENEROUS_MARK, pieces); needs a judge
    ready: Any = None  # finder.ready.Finders: D-FINE nano taught faces, the finder the browser app uses
    judge: Any = None  # judge.model.Judge, when one has been trained
    captioner: Any = None  # caption.write.Captioner, when captions are on


@dataclass
class Candidate:
    """One thing found in the photo, on its way to becoming a sticker."""

    label: str  # Florence-2's name for it
    box: tuple[int, int, int, int]  # where it is in the photo
    crop: Image.Image  # that part of the photo
    cut: Image.Image  # the crop with its background erased
    ground: np.ndarray  # which part of the (shrunken) photo this sticker shows
    sticker: Image.Image  # finished 512 x 512 sticker
    score: float = -1.0  # the judge's rating, 0.0 to 1.0; -1 when there is no judge
    caption: str = ""
    emoji: str = ""
    sure: float = -1.0  # how sure our own finder was of this box, 0.0 to 1.0; -1 when Florence-2 found it


def load_models(cutter: Path = CUTTER, judge: Path | None = JUDGE, captions: bool = False, sam: bool = False) -> Models:
    dev = data.device()
    florence, processor = finder.load(dev)
    models = Models(dev, florence, processor)
    models.cutter, models.size = load_model(cutter, dev)
    if sam:
        from shape.trace import Tracer

        models.tracer = Tracer(dev)
    if judge and judge.exists():
        from judge.model import Judge

        models.judge = Judge.load(judge)
    if captions:
        from caption.write import Captioner

        models.captioner = Captioner(dev)
    return models


def area(box: tuple[int, int, int, int]) -> int:
    left, top, right, bottom = box
    return max(0, right - left) * max(0, bottom - top)


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """How much two boxes cover the same ground: 0.0 (apart) to 1.0 (identical).

    Shared area divided by the area the two cover together.
    """
    shared = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    together = area(a) + area(b) - shared
    return shared / together if together else 0.0


def filter_regions(regions: list[dict], width: int, height: int) -> list[dict]:
    """Drop boxes too small to make a sticker and boxes that repeat another.

    When two boxes are nearly the same, the smaller one wins: a cat standing
    on a table gets almost the same box as the table, and the tighter box is
    the one drawn around the thing itself. Biggest first in the result.
    """
    kept: list[dict] = []
    for region in sorted(regions, key=lambda r: area(r["box"])):
        left, top, right, bottom = region["box"]
        if min(right - left, bottom - top) < MIN_SIDE * BOX_SLACK or area(region["box"]) < MIN_SHARE * BOX_SLACK**2 * width * height:
            continue
        if any(overlap(region["box"], other["box"]) >= SAME_BOX for other in kept):
            continue
        kept.append(region)
    return sorted(kept, key=lambda r: area(r["box"]), reverse=True)


def with_room(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """The box grown a little on every side, without leaving the photo.

    A box drawn tight often clips an ear or a tail, and our own cut-out model
    does better when it can see some background around the subject.
    """
    left, top, right, bottom = box
    dx, dy = round((right - left) * ROOM), round((bottom - top) * ROOM)
    return max(0, left - dx), max(0, top - dy), min(width, right + dx), min(height, bottom + dy)


def cut_outs(photo: Image.Image, regions: list[dict], models: Models, say) -> list[tuple[dict, tuple[int, int, int, int], Image.Image]]:
    """Step 3. For each region that worked: (region, the crop's place in the photo, the cut-out)."""
    results = []
    rooms = [with_room(region["box"], photo.width, photo.height) for region in regions]
    if models.tracer:
        traced = models.tracer.trace(photo, [region["box"] for region in regions])
    else:
        traced = [(None, 0.0)] * len(regions)
    for region, room, (strength, sure) in zip(regions, rooms, traced):
        left, top, right, bottom = room
        if strength is not None:
            if sure < MIN_SURE:
                say(f"  skipped {region['label']}: no clear shape in this box (sureness {sure:.2f})")
                continue
            strength = strength[top:bottom, left:right]
            # Firmness: inside the shape, how close to a plain "yes" SAM is.
            # Usually above 0.95. On small or blurry photos it can drop, and
            # the shape then has holes and a ragged edge.
            inside = strength > 0.5
            firm = float(strength[inside].mean()) if inside.any() else 0.0
            if firm >= MIN_FIRM or models.cutter is None:
                # SAM's scores fade slowly across an edge; steepen the fade.
                strength = np.clip((strength - 0.5) * 4 + 0.5, 0, 1)
                cut = photo.crop(room).convert("RGBA")
                cut.putalpha(Image.fromarray((strength * 255).astype(np.uint8)))
                results.append((region, room, cut))
                continue
            say(f"  {region['label']}: SAM unsure of its shape (firmness {firm:.2f}), using our own model")
        if models.cutter is not None:
            if takes_box(models.cutter):  # our box-aware model: told which thing is meant
                cut = cut_out_boxed(models.cutter, models.size, photo, region["box"], room, models.dev)
            else:  # our plain model: keeps whatever stands out in the crop
                cut = cut_out(models.cutter, models.size, photo.crop(room), models.dev)
            results.append((region, room, cut))
    return results


def ground(cut: Image.Image, room: tuple[int, int, int, int], photo_size: tuple[int, int], side: int = 128) -> np.ndarray:
    """Which part of the photo a cut-out shows, as a small yes/no picture of the whole photo."""
    try:
        alpha = tidy(cut).getchannel("A")
    except ValueError:
        alpha = cut.getchannel("A")
    whole = Image.new("L", photo_size, 0)
    whole.paste(alpha, room[:2])
    return np.asarray(whole.resize((side, side), Image.Resampling.BILINEAR)) >= 128


def candidates(photo: Image.Image, models: Models, say=print) -> list[Candidate]:
    """Steps 1 to 3: every thing found in the photo, cut out, as a plain sticker."""
    if models.ready is not None:
        found = models.ready.find(photo)
    elif models.own_finder is not None:
        from finder import own

        if models.generous:
            found = own.find(models.own_finder, photo, models.dev, own.GENEROUS_MARK, pieces=True)
        else:
            found = own.find(models.own_finder, photo, models.dev)
    else:
        found = finder.find(models.florence, models.processor, photo, TASK, models.dev)
    faces = [region for region in found if region["label"] in FACES]
    regions = filter_regions([region for region in found if region["label"] not in FACES], photo.width, photo.height)
    say(f"found {len(found)} things ({len(faces)} of them faces), kept {len(regions)} after filtering")

    def cut_all(regions: list[dict]) -> list[Candidate]:
        made = []
        for region, room, cut in cut_outs(photo, regions, models, say):
            if float(np.asarray(cut.getchannel("A")).mean()) / 255 < MIN_SUBJECT:
                say(f"  skipped {region['label']}: almost nothing left after cutting out")
                continue
            try:
                sticker = finish(cut)
            except ValueError as problem:
                say(f"  skipped {region['label']}: {problem}")
                continue
            made.append(Candidate(region["label"], region["box"], photo.crop(room), cut, ground(cut, room, photo.size), sticker, sure=region.get("sure", -1.0)))
        return made

    results = cut_all(regions)
    people = [candidate for candidate in results if candidate.label in PEOPLE]
    ownerless, used = [], []
    for face in sorted(faces, key=lambda region: region.get("sure", 0.0), reverse=True):
        if any(overlap(face["box"], other) >= 0.5 for other in used):
            continue  # the same face boxed twice
        used.append(face["box"])
        made = head(photo, face, people)
        if made is not None:
            results.append(made)
        else:
            ownerless.append(face)
    # A face no person's cut-out covers is cut out the old way, when it is big enough for that.
    return results + cut_all(filter_regions(ownerless, photo.width, photo.height))


def head(photo: Image.Image, face: dict, people: list[Candidate]) -> Candidate | None:
    """The head around a face box, trimmed out of the cut-out of the person it belongs to."""
    left, top, right, bottom = face["box"]
    w, h = right - left, bottom - top
    if min(w, h) < HEAD_MIN_SIDE or not people:
        return None
    best, cover = None, 0.0
    for person in people:
        room = with_room(person.box, photo.width, photo.height)
        try:
            tidied = tidy(person.cut)
        except ValueError:
            continue
        inside = (max(left, room[0]) - room[0], max(top, room[1]) - room[1], min(right, room[2]) - room[0], min(bottom, room[3]) - room[1])
        if inside[2] <= inside[0] or inside[3] <= inside[1]:
            continue
        filled = (np.asarray(tidied.getchannel("A").crop(inside)) > 127).sum() / (w * h)
        if filled > cover:
            best, cover = (tidied, room), float(filled)
    if best is None or cover < HEAD_COVER:
        return None
    tidied, room = best
    grown = (
        max(0, round(left - HEAD_GROW[0] * w)), max(0, round(top - HEAD_GROW[1] * h)),
        min(photo.width, round(right + HEAD_GROW[2] * w)), min(photo.height, round(bottom + HEAD_GROW[3] * h)),
    )
    # Cropping past the edge of the person's cut-out gives see-through pixels, which is what is wanted there.
    part = tidied.crop((grown[0] - room[0], grown[1] - room[1], grown[2] - room[0], grown[3] - room[1]))
    try:
        sticker = finish(part)
    except ValueError:
        return None
    return Candidate("face", grown, photo.crop(grown), part, ground(part, grown, photo.size), sticker, sure=face.get("sure", -1.0))


def drop_repeats(stickers: list[Candidate]) -> list[Candidate]:
    """Of stickers showing nearly the same part of the photo, keep the first.

    Call with the best first. Boxes can differ a lot ("man", "motorcycle")
    and still end up as almost the same cut-out.
    """
    kept: list[Candidate] = []
    for candidate in stickers:
        for other in kept:
            shared = (candidate.ground & other.ground).sum()
            together = (candidate.ground | other.ground).sum()
            if together and shared / together >= SAME_STICKER:
                break
        else:
            kept.append(candidate)
    return kept


def make_stickers(photo: Image.Image, models: Models, keep_all: bool = False, say=print) -> list[Candidate]:
    """The whole chain. Best sticker first when there is a judge."""
    # Phone photos are often stored sideways with a note saying "turn me";
    # exif_transpose obeys that note so the photo is upright.
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    photo.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
    results = candidates(photo, models, say)
    if models.judge and results:
        scores = models.judge.score(models.florence, models.processor, [c.sticker for c in results], models.dev)
        for candidate, score in zip(results, scores):
            candidate.score = score
        # Best first. With the ready-made finders, "best" for choosing between repeats is the judge's score
        # times how sure the finder was of the box, as in site/app.js: a vague box round a thing and its
        # surroundings can make a sticker the judge likes, and a sure box round the thing itself should win.
        results.sort(key=lambda c: c.score * c.sure if models.ready is not None and c.sure > 0 else c.score, reverse=True)
        for candidate in results:
            say(f"  judge: {candidate.score:.2f}  {candidate.label}")
        if not keep_all:
            results = [c for c in results if c.score >= KEEP_SCORE]
    before = len(results)
    results = drop_repeats(results)
    if models.judge:
        results.sort(key=lambda c: c.score, reverse=True)
    if len(results) < before:
        say(f"  dropped {before - len(results)} that repeated another sticker")
    if models.captioner:
        for candidate in results:
            candidate.caption, candidate.emoji = models.captioner.write(candidate.cut, candidate.label)
            if candidate.caption:
                candidate.sticker = finish(candidate.cut, candidate.caption)
            say(f"  caption: {candidate.emoji} {candidate.caption!r}  ({candidate.label})")
    else:
        from caption.write import thing_emoji

        for candidate in results:  # no caption model needed: a lookup on Florence-2's name
            candidate.emoji = thing_emoji(candidate.label)
    return results


def slug(label: str) -> str:
    """A label made safe for a file name: 'Kitchen & dining table' -> 'kitchen_dining_table'."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:40] or "thing"


def checkerboard(size: int) -> Image.Image:
    """The grey squares that stand for 'see-through' in picture editors."""
    yy, xx = np.mgrid[0:size, 0:size]
    squares = np.where((yy // 16 + xx // 16) % 2 == 0, 200, 240).astype(np.uint8)
    return Image.fromarray(np.repeat(squares[..., None], 3, 2)).convert("RGBA")


def sheet(photo: Image.Image, stickers: list[Candidate]) -> Image.Image:
    """The photo with boxes on the left, then every sticker on a checkerboard."""
    marked = finder.draw(photo, [{"box": c.box, "label": c.label} for c in stickers])
    marked.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (SIZE * (1 + len(stickers)), SIZE), (255, 255, 255))
    canvas.paste(marked, ((SIZE - marked.width) // 2, (SIZE - marked.height) // 2))
    for n, candidate in enumerate(stickers, start=1):
        tile = checkerboard(SIZE)
        tile.alpha_composite(candidate.sticker)
        note = candidate.label if candidate.score < 0 else f"{candidate.label}  (judge {candidate.score:.2f})"
        ImageDraw.Draw(tile).text((8, 6), note, fill=(0, 0, 0, 255))
        canvas.paste(tile.convert("RGB"), (n * SIZE, 0))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="One photo in, several stickers out")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <photo name>_stickers next to the photo")
    parser.add_argument("--sam", action="store_true", help="cut out with ready-made SAM instead of our own model")
    parser.add_argument("--own-finder", action="store_true", help="find things with our own finder instead of Florence-2")
    parser.add_argument("--ready-finder", action="store_true", help="find things and faces with D-FINE nano taught faces, as the browser app does (finder/ready.py)")
    parser.add_argument("--generous", action="store_true", help="with --own-finder: propose many more boxes (lower pass mark, zoomed-in pieces) and leave the sorting to the judge")
    parser.add_argument("--model", type=Path, default=CUTTER, help="which of our trained cut-out models to use")
    parser.add_argument("--captions", action="store_true", help="write a short caption under each sticker")
    parser.add_argument("--keep-all", action="store_true", help="keep stickers the judge would drop")
    args = parser.parse_args()

    out_dir = args.out_dir or args.photo.with_name(args.photo.stem + "_stickers")
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(args.photo) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    photo.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)

    started = time.perf_counter()
    models = load_models(args.model, captions=args.captions, sam=args.sam)
    if args.ready_finder:
        from finder import ready

        models.ready = ready.load(models.dev)
    if args.own_finder:
        from finder import own

        models.own_finder = own.load(own.DEFAULT, models.dev)
        models.generous = args.generous
    print(f"models ready in {time.perf_counter() - started:.1f}s  (judge: {'yes' if models.judge else 'not trained yet'})")

    started = time.perf_counter()
    stickers = make_stickers(photo, models, keep_all=args.keep_all)
    for n, candidate in enumerate(stickers, start=1):
        webp = to_webp(candidate.sticker)
        out = out_dir / f"{args.photo.stem}_{n}_{slug(candidate.label)}.webp"
        out.write_bytes(webp)
        print(f"saved {out.name}  ({len(webp) / 1000:.0f} KB)")
    print(f"{len(stickers)} stickers in {time.perf_counter() - started:.1f}s")

    if stickers:
        sheet_path = out_dir / "sheet.png"
        sheet(photo, stickers).save(sheet_path)
        print(f"sheet (photo with boxes, then each sticker): {sheet_path}")
    else:
        print("no stickers made from this photo")


if __name__ == "__main__":
    main()
