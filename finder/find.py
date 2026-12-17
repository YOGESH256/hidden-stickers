"""Find the distinct things in a photo (step 1 of the sticker pipeline).

    python -m finder.find street.jpg

Uses Florence-2, a ready-made model from Microsoft that we do not train. Given
a photo and a task word it writes out boxes and short descriptions:

    <OD>                     the objects it recognises, one name each
    <DENSE_REGION_CAPTION>   many regions, each with a few words of description

This uses the build published as florence-community/Florence-2-base, which
loads with the standard transformers library. (Microsoft's original upload
needs a package that cannot be installed on a Mac.)

Prints what was found and how long it took, and saves a copy of the photo
with the boxes drawn on it.
"""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Florence2ForConditionalGeneration

MODEL = "florence-community/Florence-2-base"
TASKS = ("<OD>", "<DENSE_REGION_CAPTION>")


def load(dev: torch.device):
    """The model and its helper that turns photos and task words into numbers."""
    processor = AutoProcessor.from_pretrained(MODEL)
    model = Florence2ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float32)
    return model.to(dev).eval(), processor


@torch.no_grad()
def find(model, processor, image: Image.Image, task: str, dev: torch.device) -> list[dict]:
    """Regions of `image` for one task: [{"box": (left, top, right, bottom), "label": "..."}]."""
    image = image.convert("RGB")
    inputs = processor(text=task, images=image, return_tensors="pt").to(dev)
    ids = model.generate(**inputs, max_new_tokens=512, num_beams=3, do_sample=False)
    text = processor.batch_decode(ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(text, task=task, image_size=(image.width, image.height))[task]
    return [
        {"box": tuple(round(v) for v in box), "label": label.strip()}
        for box, label in zip(parsed["bboxes"], parsed["labels"])
    ]


def draw(image: Image.Image, regions: list[dict]) -> Image.Image:
    """A copy of the photo with each region's box and label drawn on it."""
    out = image.convert("RGB").copy()
    pen = ImageDraw.Draw(out)
    width = max(2, out.width // 300)
    for region in regions:
        left, top, right, bottom = region["box"]
        pen.rectangle((left, top, right, bottom), outline=(255, 40, 120), width=width)
        pen.text((left + width + 2, top + width + 1), region["label"], fill=(255, 255, 0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the things in a photo with Florence-2")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--device", default=None, help="mps or cpu (default: mps when available)")
    args = parser.parse_args()

    dev = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    started = time.perf_counter()
    model, processor = load(dev)
    print(f"model ready on {dev} in {time.perf_counter() - started:.1f}s")

    with Image.open(args.photo) as opened:
        image = opened.convert("RGB")
    print(f"photo: {args.photo.name}, {image.width} x {image.height}")
    for task in TASKS:
        started = time.perf_counter()
        regions = find(model, processor, image, task, dev)
        print(f"\n{task}: {len(regions)} regions in {time.perf_counter() - started:.1f}s")
        for region in regions:
            print(f"  {region['box']}  {region['label']}")
        out = args.photo.with_name(f"{args.photo.stem}_found_{task.strip('<>').lower()}.png")
        draw(image, regions).save(out)
        print(f"  drawn on: {out}")


if __name__ == "__main__":
    main()
