"""Final exam for a mixed-data model, plus a picture sheet to judge by eye.

    python -m cutout.exam_mix --model runs/mix_256/best.pt

Scores the model on photos set aside by each dataset's authors and never used
in training: 3,669 pet photos and 500 portraits. DUTS has no such set here, so
for it the photos held back during training are shown on the sheet instead.

Sheet columns: photo, right answer, the model's answer, the cut-out.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data, mix
from .predict import load_model
from .train_mix import HELD_BACK, score, to_device


@torch.no_grad()
def sheet_rows(model, photos: np.ndarray, strength: np.ndarray, picks: np.ndarray, dev: torch.device) -> list[Image.Image]:
    rows = []
    size = photos.shape[1]
    yy, xx = np.mgrid[0:size, 0:size]
    checks = np.where(((yy // 16 + xx // 16) % 2)[..., None] == 0, 200, 240).astype(np.float32)
    for i in picks:
        x, _ = to_device(photos[i : i + 1], strength[i : i + 1], dev)
        guess = model(x).sigmoid()[0, 0].cpu().numpy()
        photo = np.asarray(photos[i])
        cutout = (photo * guess[..., None] + checks * (1 - guess[..., None])).astype(np.uint8)
        row = Image.new("RGB", (4 * size, size))
        tiles = (photo, np.repeat(np.asarray(strength[i])[..., None], 3, 2), np.repeat((guess * 255).astype(np.uint8)[..., None], 3, 2), cutout)
        for col, tile in enumerate(tiles):
            row.paste(Image.fromarray(tile), (col * size, 0))
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a mixed-data cut-out model")
    parser.add_argument("--model", type=Path, default=data.ROOT / "runs" / "mix_256" / "best.pt")
    parser.add_argument("--per-set", type=int, default=4, help="photos per dataset on the sheet")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dev = data.device()
    model, size = load_model(args.model, dev)
    if model.head.out_channels != 1:
        raise SystemExit("this is a pets-only model: use  python -m cutout.evaluate")
    rng = np.random.default_rng(args.seed)
    rows = []
    for source in ("pets", "p3m"):
        photos, strength = mix.load(source, "exam", size)
        result = score(model, photos, strength, np.arange(len(photos)), dev)
        print(f"{source}: subject IoU {result:.3f} on {len(photos)} exam photos at {size} px")
        rows += sheet_rows(model, photos, strength, rng.choice(len(photos), args.per_set, replace=False), dev)
    # DUTS: the photos held back during training (same split rule as train_mix.py).
    photos, strength = mix.load("duts", "train", size)
    held = np.random.default_rng(args.seed).permutation(len(photos))[: max(1, int(len(photos) * HELD_BACK))]
    print(f"duts: subject IoU {score(model, photos, strength, held, dev):.3f} on {len(held)} held-back photos (not an official exam set)")
    rows += sheet_rows(model, photos, strength, held[: args.per_set], dev)

    canvas = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    for n, row in enumerate(rows):
        canvas.paste(row, (0, n * row.height))
    out = args.model.parent / "exam_sheet.png"
    canvas.save(out)
    print(f"sheet (photo | right answer | model's answer | cut-out): {out}")


if __name__ == "__main__":
    main()
