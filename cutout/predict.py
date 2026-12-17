"""Use the trained model: photo in, cut-out out.

    python -m cutout.predict my_dog.jpg
    python -m cutout.predict my_dog.jpg --out dog_cutout.png --model runs/pets_128/best.pt

The result is a PNG with a see-through background.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import data
from .model import BORDER, PET, UNet


def load_model(path: Path, dev: torch.device) -> tuple[UNet, int]:
    """The saved model and the photo size it was trained at."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    # Pets-only models choose between 3 classes; mixed-data models give 1 number.
    model = UNet(num_classes=saved.get("classes", 3), inputs=saved.get("inputs", 3))
    model.load_state_dict(saved["model"])
    return model.to(dev).eval(), int(saved["size"])


@torch.no_grad()
def subject_strength(model: UNet, size: int, image: Image.Image, dev: torch.device) -> np.ndarray:
    """For every pixel of `image`: how much it belongs to the subject, 0.0 to 1.0.

    The model works at its own small size, so the photo is shrunk, judged, and
    the answer stretched back to the photo's real size.
    """
    small = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    x = data.to_model_input(torch.from_numpy(np.array(small)).unsqueeze(0).to(dev))
    scores = model(x)
    if scores.shape[1] == 1:
        # Mixed-data model: one number per pixel, already "how much subject".
        strength = scores.sigmoid()[:, 0]
    else:
        # Pets-only model. Pet pixels are fully kept. Border pixels are the
        # outline itself, so they are kept at half strength: a soft edge.
        probs = scores.softmax(dim=1)
        strength = probs[:, PET] + 0.5 * probs[:, BORDER]
    full = F.interpolate(strength.unsqueeze(1), size=(image.height, image.width), mode="bilinear", align_corners=False)
    return full[0, 0].clamp(0, 1).cpu().numpy()


def cut_out(model: UNet, size: int, image: Image.Image, dev: torch.device) -> Image.Image:
    """`image` with its background made see-through."""
    strength = subject_strength(model, size, image, dev)
    result = image.convert("RGBA")
    result.putalpha(Image.fromarray((strength * 255).astype(np.uint8)))
    return result


def takes_box(model: UNet) -> bool:
    """True for the box-aware model (4 inputs per pixel), False for the plain one (3)."""
    return model.down[0][0].in_channels == 4


@torch.no_grad()
def cut_out_boxed(model: UNet, size: int, photo: Image.Image, box: tuple[int, int, int, int], frame: tuple[int, int, int, int], dev: torch.device) -> Image.Image:
    """The part of `photo` inside `frame`, keeping only the thing that `box` was drawn for.

    For the box-aware model (cutout/train_boxed.py). `frame` is the box with
    some room around it; the model sees the frame and is told where the box is.
    """
    from .boxed import box_layer, picture
    from .train_boxed import to_input

    x = to_input(picture(photo.convert("RGB"), frame, size)[None], box_layer(box, frame, size)[None], dev)
    strength = model(x).sigmoid()
    width, height = frame[2] - frame[0], frame[3] - frame[1]
    full = F.interpolate(strength, size=(height, width), mode="bilinear", align_corners=False)
    result = photo.crop(frame).convert("RGBA")
    result.putalpha(Image.fromarray((full[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut the subject out of a photo")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <photo name>_cutout.png next to the photo")
    parser.add_argument("--model", type=Path, default=data.ROOT / "runs" / "mix_128" / "best.pt")
    args = parser.parse_args()

    dev = data.device()
    model, size = load_model(args.model, dev)
    with Image.open(args.photo) as image:
        result = cut_out(model, size, image, dev)
    out = args.out or args.photo.with_name(args.photo.stem + "_cutout.png")
    result.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
