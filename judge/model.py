"""The judge: looks at a finished sticker and says how good it is, 0.0 to 1.0.

It is built from two parts.

1. A frozen encoder. Florence-2's picture-reading half, which we already have
   loaded for finding things. It turns a picture into 768 numbers that
   describe what is in it. "Frozen" means we never change it.

2. A tiny scorer that we train: one weight per number plus one offset, 769
   values in all. It learns which of those 768 numbers go with stickers we
   marked good and which with stickers we marked bad.

Because only the 769 values are trained, a few hundred examples and a few
seconds are enough.

The 768 numbers are the ones Florence-2 hands on to its own text-writing
half. The browser version of Florence-2 (site/) gives exactly these too, so
one trained judge works in both places.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

GREY = (128, 128, 128)  # stickers are see-through; the encoder needs a solid picture


def on_grey(sticker: Image.Image) -> Image.Image:
    """The sticker on a plain grey square, so its white outline stays visible."""
    back = Image.new("RGBA", sticker.size, GREY + (255,))
    back.alpha_composite(sticker.convert("RGBA"))
    return back.convert("RGB")


@torch.no_grad()
def features(florence, processor, stickers: list[Image.Image], dev: torch.device, batch: int = 4) -> np.ndarray:
    """768 describing numbers for each sticker. Shape: (how many, 768)."""
    rows = []
    for start in range(0, len(stickers), batch):
        pictures = [on_grey(s) for s in stickers[start : start + batch]]
        pixels = processor.image_processor(images=pictures, return_tensors="pt")["pixel_values"].to(dev)
        # The encoder gives 768 numbers for each of 577 patches of the picture.
        # Averaging over the patches leaves one set of 768 per picture.
        patches = florence.get_image_features(pixel_values=pixels).pooler_output
        rows.append(patches.mean(dim=1).float().cpu().numpy())
    return np.concatenate(rows) if rows else np.zeros((0, 768), dtype=np.float32)


class Judge:
    """The trained scorer: score = squash(weights . tidy(features) + offset)."""

    def __init__(self, mean: np.ndarray, spread: np.ndarray, weights: np.ndarray, offset: float):
        self.mean, self.spread, self.weights, self.offset = mean, spread, weights, offset

    def score_features(self, rows: np.ndarray) -> np.ndarray:
        # Bring every number to a similar range first (subtract the usual
        # value, divide by the usual spread), then add them up by weight.
        total = ((rows - self.mean) / self.spread) @ self.weights + self.offset
        return 1 / (1 + np.exp(-total))  # squash to 0..1

    def score(self, florence, processor, stickers: list[Image.Image], dev: torch.device) -> list[float]:
        return [float(s) for s in self.score_features(features(florence, processor, stickers, dev))]

    def save(self, path: Path, **notes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = {"mean": self.mean, "spread": self.spread, "weights": self.weights}
        torch.save({**{k: torch.from_numpy(v) for k, v in saved.items()}, "offset": self.offset, **notes}, path)

    @classmethod
    def load(cls, path: Path) -> "Judge":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        return cls(saved["mean"].numpy(), saved["spread"].numpy(), saved["weights"].numpy(), float(saved["offset"]))
