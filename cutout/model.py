"""The cut-out model: a small U-Net.

Photo in, one answer per pixel out: pet, background, or border.

Shape of the model, for a 128 x 128 photo:

    going down (the encoder): look at the photo at smaller and smaller sizes
        128 -> 64 -> 32 -> 16 -> 8
    going up (the decoder): paint the answer back at larger and larger sizes
        8 -> 16 -> 32 -> 64 -> 128

On the way down the model learns *what* is in the photo but loses *where*
exactly. So on the way up, each step is also handed the matching picture from
the way down (a "skip connection"), which still has the sharp positions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# What each output number means. Matches the dataset's own labels (data.py).
PET, BACKGROUND, BORDER = 0, 1, 2
NUM_CLASSES = 3


def block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Two rounds of: look at each pixel's 3 x 3 neighbourhood, then tidy up."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 512), num_classes: int = NUM_CLASSES, inputs: int = 3):
        super().__init__()
        # Way down: one block per size. `widths` is how many numbers describe
        # each pixel at that size: few at full size, many when the picture is tiny.
        self.down = nn.ModuleList()
        # A photo has 3 numbers per pixel: red, green, blue. The box-aware
        # model gets a 4th: "is this pixel inside the box?" (cutout/boxed.py).
        channels = inputs
        for width in widths:
            self.down.append(block(channels, width))
            channels = width
        # Way up: each block gets the upsized picture plus the skip connection.
        self.up = nn.ModuleList()
        for width in reversed(widths[:-1]):
            self.up.append(block(channels + width, width))
            channels = width
        # Last step: turn each pixel's description into 3 scores, one per class.
        self.head = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x)
            if i < len(self.down) - 1:
                skips.append(x)  # remember this size for the way up
                x = F.max_pool2d(x, 2)  # halve the picture
        for layer in self.up:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        return self.head(x)  # shape: (photos, 3 classes, height, width)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
