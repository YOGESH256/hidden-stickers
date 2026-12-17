"""A judge that needs no Florence-2: it looks through our own cut-out model's eyes.

    python -m judge.own          # train it from data/judge/labels.csv

The judge in judge/model.py borrows Florence-2's picture encoder. The browser
version of the app has no Florence-2 (340 MB is too much for a phone), so this
judge borrows the encoder of a model the page loads anyway: our cut-out U-Net.

How a sticker becomes numbers: the U-Net's first half ("the way down") looks
at the sticker at five sizes. At each size we take, for every channel, its
average and its peak over the picture. That gives 1,984 numbers. A scorer with
one weight per number is trained on them, exactly as in judge/train.py.

Its accuracy is lower than the Florence-2 judge's, because our encoder has
seen far fewer pictures.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from cutout import data
from cutout.model import UNet
from cutout.predict import load_model

from .collect import ITEMS
from .label import read_labels
from .model import Judge, on_grey
from .train import fit

CUTTER = data.ROOT / "runs" / "boxed_128" / "best.pt"
OUT = data.ROOT / "runs" / "judge" / "judge_own.pt"
SIZE = 256  # the sticker is shrunk to this before the encoder sees it
FOLDS = 5
PULLS = (0.01, 0.1, 1.0, 10.0)  # how hard the weights are pulled towards zero


class CutterWithEyes(nn.Module):
    """Our cut-out model, giving two answers at once.

    answer    the usual one: for every pixel, "is this the thing in the box?"
    features  1,984 numbers describing the whole picture, read off the way down
    """

    def __init__(self, net: UNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skips, levels = [], []
        for i, layer in enumerate(self.net.down):
            x = layer(x)
            levels.append(x)
            if i < len(self.net.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        features = torch.cat([torch.cat([level.mean(dim=(2, 3)), level.amax(dim=(2, 3))], dim=1) for level in levels], dim=1)
        for layer in self.net.up:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        return self.net.head(x), features


def sticker_input(stickers: list[Image.Image], size: int = SIZE) -> torch.Tensor:
    """Stickers -> the 4-layer pictures the cut-out model reads.

    Each sticker is put on grey and shrunk. The 4th layer, "inside the box",
    is set to yes everywhere: the whole picture is the thing to look at.
    """
    pictures = [np.asarray(on_grey(s).resize((size, size), Image.Resampling.BILINEAR)) for s in stickers]
    rgb = data.to_model_input(torch.from_numpy(np.stack(pictures)))
    return torch.cat([rgb, torch.full_like(rgb[:, :1], 2.0)], dim=1)


@torch.no_grad()
def features(eyes: CutterWithEyes, stickers: list[Image.Image], dev: torch.device, size: int = SIZE) -> np.ndarray:
    rows = []
    for start in range(0, len(stickers), 16):
        rows.append(eyes(sticker_input(stickers[start : start + 16], size).to(dev))[1].cpu().numpy())
    return np.concatenate(rows)


def hidden_scores(rows: np.ndarray, good: np.ndarray, pull: float, seed: int) -> np.ndarray:
    """Each sticker's score from a judge that did not see it while training."""
    order = np.random.default_rng(seed).permutation(len(rows))
    scores = np.zeros(len(rows))
    for fold in range(FOLDS):
        hidden = order[fold::FOLDS]
        seen = np.setdiff1d(order, hidden)
        scores[hidden] = fit(rows[seen], good[seen], pull).score_features(rows[hidden])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the judge that uses our own encoder")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    labels = read_labels()
    good = np.array([value for _, value in labels])
    print(f"{len(labels)} labelled stickers: {int(good.sum())} good, {int(len(good) - good.sum())} bad")
    dev = data.device()
    net, _ = load_model(CUTTER, dev)
    eyes = CutterWithEyes(net).eval()
    stickers = [Image.open(ITEMS / f"{name}.webp").convert("RGBA") for name, _ in labels]
    rows = features(eyes, stickers, dev)

    print(f"always giving the more common answer: {max(good.mean(), 1 - good.mean()):.0%} right")
    results = {}
    for pull in PULLS:
        scores = hidden_scores(rows, good, pull, args.seed).clip(1e-6, 1 - 1e-6)
        right = float(((scores >= 0.5) == (good == 1)).mean())
        # Surprise: small when the judge is sure and right, large when sure and wrong.
        surprise = float(-(good * np.log(scores) + (1 - good) * np.log(1 - scores)).mean())
        unsure = float(((scores > 0.1) & (scores < 0.9)).mean())
        results[pull] = (right, surprise)
        print(f"  pull {pull:<5}: {right:.0%} right on hidden stickers, surprise {surprise:.2f}, scores between 0.1 and 0.9: {unsure:.0%}")
    # Picked by surprise, not by share right: a judge that says 1.00 to a bad
    # sticker is worse than one that says 0.60, though both count as one mistake.
    best = min(results, key=lambda pull: results[pull][1])
    judge = fit(rows, good, best)
    judge.save(OUT, accuracy=results[best][0], labelled=len(labels), size=SIZE)
    print(f"saved {OUT}  (pull {best}, {results[best][0]:.0%} right on hidden stickers)")


if __name__ == "__main__":
    main()
