"""Exam for the cut-out model with boxes as our finder draws them, not as they should be.

    python -m cutout.exam_wobble runs/boxed_128/best.pt runs/boxed_128_wobble/best.pt

Each of the 1,487 exam things is shown with its box moved (cutout/boxed.py,
WOBBLE) and with more or less room around that box. The mark is the overlap
with the WHOLE thing: whatever fell outside the view counts as missed, so a
tight view cannot look good by hiding the part it lost.

    exact box   the old exam: the true box, 8% room
    good        overlap of 0.5 or more
    clean       overlap of 0.75 or more
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import boxed, data
from .predict import load_model
from .train_boxed import to_input


@torch.no_grad()
def overlaps(model, split: str, dev: torch.device) -> np.ndarray:
    """Per thing: the area the cut-out and the whole thing share / the area either covers."""
    photos, boxes, strength = boxed.load(split)
    outside_path = data.CACHE / f"boxed_{split}_outside.npy"
    outside = np.load(outside_path) if outside_path.exists() else np.zeros(len(photos), np.float32)
    marks = []
    for start in range(0, len(photos), 64):
        chunk = slice(start, start + 64)
        guess = (model(to_input(photos[chunk], boxes[chunk], dev))[:, 0] > 0).cpu().numpy()
        truth = np.asarray(strength[chunk]) > 127
        shared = (guess & truth).sum(axis=(1, 2))
        either = (guess | truth).sum(axis=(1, 2)) + outside[chunk]
        marks.append(shared / np.maximum(either, 1))
    return np.concatenate(marks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score cut-out models with wobbly boxes")
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    dev = data.device()
    splits = [("exact box, 8% room", "exam")] + [(f"wobbly box, {round(room * 100)}% room", f"wobble_exam_{round(room * 100):02d}") for room in boxed.WOBBLE_EXAM_ROOMS]
    for path in args.models:
        model, _ = load_model(path, dev)
        print(path)
        for name, split in splits:
            marks = overlaps(model.eval(), split, dev)
            print(f"  {name:<22} average overlap {marks.mean():.3f} | good {(marks >= 0.5).mean():.0%} | clean {(marks >= 0.75).mean():.0%}")


if __name__ == "__main__":
    main()
