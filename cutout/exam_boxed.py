"""Final exam for the box-aware model, side by side with the alternatives.

    python -m cutout.exam_boxed
    python -m cutout.exam_boxed --model runs/boxed_128/best.pt --no-sam

Uses the 500 COCO photos set aside by cutout/boxed.py and never trained on.
Every example is one boxed thing. Three cutters get the same picture and the
same box, and are scored against the same answer:

    ours, box-aware   the model from train_boxed.py
    ours, no box      the earlier model (runs/mix_128), which cannot see the box
    SAM               the ready-made model the pipeline uses

Score: IoU per example, averaged. 1.0 is perfect. Also saves a picture sheet:
picture with box | right answer | ours no box | ours box-aware | SAM.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import boxed, data
from .predict import load_model
from .train_boxed import to_input


def iou(guess: np.ndarray, truth: np.ndarray) -> float:
    union = (guess | truth).sum()
    return float((guess & truth).sum() / union) if union else 1.0


@torch.no_grad()
def our_guesses(model, photos: np.ndarray, boxes: np.ndarray | None, dev: torch.device) -> np.ndarray:
    """Yes/no pictures from one of our models; `boxes` is None for the model that takes no box."""
    out = []
    for start in range(0, len(photos), 64):
        chunk = slice(start, start + 64)
        if boxes is None:
            x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[chunk])).to(dev))
        else:
            x = to_input(photos[chunk], boxes[chunk], dev)
        out.append((model(x)[:, 0] > 0).cpu().numpy())
    return np.concatenate(out)


def sam_guesses(listing: list[dict], dev: torch.device) -> np.ndarray:
    """SAM's yes/no picture for every exam example, brought to the same 128 x 128 view."""
    from shape.trace import Tracer

    tracer = Tracer(dev)
    out = np.zeros((len(listing), boxed.SIZE, boxed.SIZE), dtype=bool)
    by_photo: dict[str, list[int]] = {}
    for n, item in enumerate(listing):
        by_photo.setdefault(item["file"], []).append(n)
    for count, (file, numbers) in enumerate(by_photo.items(), start=1):
        with Image.open(boxed.COCO / "val2017" / file) as opened:
            photo = opened.convert("RGB")
        traced = tracer.trace(photo, [tuple(listing[n]["box"]) for n in numbers])
        for n, (strength, _) in zip(numbers, traced):
            whole = Image.fromarray((strength * 255).astype(np.uint8))
            view = whole.resize((boxed.SIZE, boxed.SIZE), Image.Resampling.BILINEAR, box=tuple(listing[n]["frame"]))
            out[n] = np.asarray(view) > 127
        if count % 100 == 0:
            print(f"  SAM: {count}/{len(by_photo)} photos", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the box-aware cut-out model")
    parser.add_argument("--model", type=Path, default=data.ROOT / "runs" / "boxed_128" / "best.pt")
    parser.add_argument("--plain", type=Path, default=data.ROOT / "runs" / "mix_128" / "best.pt", help="our earlier model, no box")
    parser.add_argument("--no-sam", action="store_true", help="skip SAM (faster)")
    parser.add_argument("--rows", type=int, default=12, help="examples on the picture sheet")
    args = parser.parse_args()

    dev = data.device()
    photos, boxes, strength = boxed.load("exam")
    truth = np.asarray(strength) > 127
    listing = json.loads((data.CACHE / "boxed_exam_list.json").read_text())
    print(f"{len(photos)} boxed things from {len({item['file'] for item in listing})} exam photos")

    guesses: dict[str, np.ndarray] = {}
    plain, _ = load_model(args.plain, dev)
    guesses["ours, no box"] = our_guesses(plain, photos, None, dev)
    model, _ = load_model(args.model, dev)
    guesses["ours, box-aware"] = our_guesses(model, photos, boxes, dev)
    if not args.no_sam:
        guesses["SAM"] = sam_guesses(listing, dev)

    scores = {name: np.array([iou(g, t) for g, t in zip(guess, truth)]) for name, guess in guesses.items()}
    for name, values in scores.items():
        print(f"{name:16s} IoU {values.mean():.3f}   (share of examples above 0.8: {(values > 0.8).mean():.0%})")

    picks = np.random.default_rng(0).choice(len(photos), min(args.rows, len(photos)), replace=False)
    size, names = boxed.SIZE, list(guesses)
    sheet = Image.new("RGB", (size * (2 + len(names)), size * len(picks)))
    for row, n in enumerate(picks):
        shown = Image.fromarray(np.asarray(photos[n]))
        edge = np.argwhere(np.asarray(boxes[n]) > 127)
        (top, left), (bottom, right) = edge.min(0), edge.max(0)
        ImageDraw.Draw(shown).rectangle((left, top, right, bottom), outline=(255, 40, 120))
        tiles = [shown, Image.fromarray(np.asarray(strength[n]))] + [Image.fromarray((guesses[name][n] * 255).astype(np.uint8)) for name in names]
        for col, tile in enumerate(tiles):
            sheet.paste(tile.convert("RGB"), (col * size, row * size))
    out = args.model.parent / "exam_sheet.png"
    sheet.save(out)
    print(f"sheet (picture with box | right answer | {' | '.join(names)}): {out}")


if __name__ == "__main__":
    main()
