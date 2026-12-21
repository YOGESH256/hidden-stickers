"""A test finder whose eyes are borrowed: EfficientNet-B0, already trained on ImageNet.

    python -m finder.train_own --backbone efficientnet --teacher --out runs/finder_borrowed
    python -m finder.train_own --backbone efficientnet --fresh-eyes --teacher --out runs/finder_fresh   # the same shape, starting from nothing

Why: our own finder can learn 200 photos by heart, yet finds only 6 in 10
things on the 9,000 photos it was trained on and fewer on new ones. It has
seen too few photos to learn to see in general. ImageNet is 1.3 million
labelled photos; a model trained on it already knows edges, fur, wheels and
faces. This file asks one question: with eyes like that and the very same
lessons, does the finder find more?

The way down is EfficientNet-B0 (4 million numbers). The way up and the
answer layer are ours, as in finder/own.py: the picture is painted back up to
a quarter of the photo's size, handed the sharper pictures from the way down
at each step, and answered in the same 85 pictures. So the lessons, the
marking and the reading-off of boxes are exactly those of our own finder.

--fresh-eyes builds the same shape with untrained numbers. It tells apart
"the borrowed knowledge helps" from "this shape of model is simply better".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cutout.model import block

from . import own

NAME = "google/efficientnet-b0"
TAPS = (2, 4, 10, 15)  # the blocks whose pictures are kept: 1/4, 1/8, 1/16 and 1/32 of the photo's size
WIDTHS = (24, 40, 112, 320)  # how many numbers describe each square at those four sizes
UP = 128  # the same as our own finder's answer depth


class Finder(nn.Module):
    def __init__(self, outputs: int = own.OUTPUTS_EXTRA, size: int = own.SIZE, pretrained: bool = True):
        super().__init__()
        from transformers import EfficientNetConfig, EfficientNetModel

        self.size = size
        eyes = EfficientNetModel.from_pretrained(NAME) if pretrained else EfficientNetModel(EfficientNetConfig.from_pretrained(NAME))
        # Only the way down is used: the layers that turned it into one answer for the whole photo are dropped.
        self.stem, self.blocks = eyes.embeddings, eyes.encoder.blocks
        # ImageNet models expect the photo scaled their own way; ours arrive scaled as cutout.data.to_model_input does it.
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("spread", torch.tensor((0.47853944, 0.4732864, 0.47434163)).view(1, 3, 1, 1))
        self.up = nn.ModuleList()
        channels = WIDTHS[-1]
        for width in reversed(WIDTHS[:-1]):
            self.up.append(block(channels + width, UP))
            channels = UP
        self.head = nn.Conv2d(UP, outputs, 1)

    def forward(self, x: torch.Tensor, deep: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(((x * 0.25 + 0.5) - self.mean) / self.spread)
        skips = []
        for i, layer in enumerate(self.blocks):
            x = layer(x)
            if i in TAPS:
                skips.append(x)
        x = bottom = skips.pop()
        for layer in self.up:  # 7 -> 14 -> 28 -> 56 squares across, for a 224 pixel photo
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        answer = self.head(x)
        return (answer, bottom) if deep else answer
