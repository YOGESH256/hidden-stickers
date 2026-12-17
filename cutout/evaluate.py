"""Final exam: score the saved model on the official test photos, and make a
picture sheet to judge by eye.

    python -m cutout.evaluate --model runs/pets_128/best.pt

The test photos were never used in training, so this score says how the model
does on photos it has not seen. The sheet shows 8 random test photos (picked
by a fixed seed, not chosen for looking good): photo, right answer, the
model's answer, and the resulting cut-out.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data
from .model import BORDER, PET
from .predict import load_model
from .train import CLASS_NAMES, score

# Colours for drawing an answer: pet white, background black, border grey.
PALETTE = np.array([[255, 255, 255], [0, 0, 0], [128, 128, 128]], dtype=np.uint8)


@torch.no_grad()
def sheet(model, photos: torch.Tensor, masks: torch.Tensor, dev: torch.device, count: int, seed: int) -> Image.Image:
    picks = torch.randperm(len(photos), generator=torch.Generator().manual_seed(seed))[:count]
    size = photos.shape[1]
    canvas = Image.new("RGB", (4 * size, count * size), (255, 0, 255))
    for row, i in enumerate(picks.tolist()):
        photo = photos[i].numpy()
        probs = model(data.to_model_input(photos[i : i + 1].to(dev))).softmax(dim=1)[0].cpu()
        guess = probs.argmax(dim=0).numpy()
        strength = (probs[PET] + 0.5 * probs[BORDER]).clamp(0, 1).numpy()[..., None]
        # Cut-out shown on a checkerboard so see-through areas are obvious.
        yy, xx = np.mgrid[0:size, 0:size]
        checks = np.where(((yy // 8 + xx // 8) % 2)[..., None] == 0, 200, 240).astype(np.float32)
        cutout = (photo * strength + checks * (1 - strength)).astype(np.uint8)
        for col, tile in enumerate((photo, PALETTE[masks[i].numpy()], PALETTE[guess], cutout)):
            canvas.paste(Image.fromarray(tile), (col * size, row * size))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the cut-out model on the test photos")
    parser.add_argument("--model", type=Path, default=data.ROOT / "runs" / "pets_128" / "best.pt")
    parser.add_argument("--count", type=int, default=8, help="photos on the sheet")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dev = data.device()
    model, size = load_model(args.model, dev)
    photos, masks = data.load("test", size)
    result = score(model, photos, masks, dev)
    print(f"test photos: {len(photos)} at {size} px")
    print(f"mean IoU {result['mean']:.3f}  " + "  ".join(f"{c} {result[c]:.3f}" for c in CLASS_NAMES))

    out = args.model.parent / "test_sheet.png"
    sheet(model, photos, masks, dev, args.count, args.seed).save(out)
    print(f"sheet (photo | right answer | model's answer | cut-out): {out}")


if __name__ == "__main__":
    main()
