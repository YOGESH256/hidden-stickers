"""Turn a photo into a chat sticker.

    python -m sticker.make my_dog.jpg
    python -m sticker.make photo1.jpg photo2.jpg --out-dir stickers/

Steps: cut the subject out (the model from cutout/), tidy the cut-out, add a
white outline, centre it on a 512 x 512 see-through square and save it as
WebP small enough for WhatsApp.

WhatsApp's rules (github.com/WhatsApp/stickers): exactly 512 x 512 pixels,
WebP, see-through background, at most 100 KB; an 8 pixel white outline and a
16 pixel margin are recommended.
"""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from cutout import data
from cutout.predict import cut_out, load_model

SIZE = 512  # sticker width and height
MARGIN = 16  # empty space kept around the outline
OUTLINE = 8  # thickness of the white outline
MAX_BYTES = 100_000  # WhatsApp's limit for one sticker
TEXT_BAND = 76  # height kept free at the bottom when a caption is added
TEXT_COLOUR = (30, 30, 30, 255)
# First font found is used. All ship with macOS; the last resort is Pillow's own.
FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def blobs(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Number every connected area of a yes/no picture.

    Returns a picture of area numbers (0 where `mask` is no) and each area's
    size; area number n has size sizes[n - 1].
    """
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    sizes: list[int] = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if labels[y0, x0]:
            continue  # already part of an area we walked through
        number = len(sizes) + 1
        labels[y0, x0] = number
        stack, size = [(y0, x0)], 0
        while stack:  # spread out from this dot to every touching "yes" dot
            y, x = stack.pop()
            size += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = number
                    stack.append((ny, nx))
        sizes.append(size)
    return labels, sizes


def largest_blob(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected area of a yes/no picture.

    A cut-out often has a few stray patches of background marked as subject.
    Each would get its own white outline and look like litter, so everything
    except the main shape is dropped.
    """
    labels, sizes = blobs(mask)
    return labels == 1 + int(np.argmax(sizes)) if sizes else mask


def fill_small_holes(mask: np.ndarray, biggest: float = 0.03) -> np.ndarray:
    """Close small gaps inside the subject.

    Where the cut-out model was unsure (a dark seat, a shadow on a shirt) it
    leaves little see-through holes. A hole is an empty area that does not
    reach the picture's edge. Small ones are filled; big ones are kept, since
    the gap between an arm and a body is supposed to be see-through.
    """
    labels, sizes = blobs(~mask)
    at_edge = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    limit = biggest * mask.sum()
    filled = mask.copy()
    for number, size in enumerate(sizes, start=1):
        if number not in at_edge and size <= limit:
            filled |= labels == number
    return filled


def threshold(image: Image.Image, level: int) -> Image.Image:
    """Hard yes/no picture: white where `image` is above `level`, black elsewhere."""
    return image.point([255 if value > level else 0 for value in range(256)])


def tidy(cutout: Image.Image) -> Image.Image:
    """Drop stray patches and make the soft edge crisper."""
    cutout = cutout.convert("RGBA")
    alpha = cutout.getchannel("A")
    # Find the main shape on a small copy (fast), then apply it at full size.
    small = alpha.copy()
    small.thumbnail((128, 128), Image.Resampling.BILINEAR)
    keep = largest_blob(np.asarray(small) >= 128)
    if not keep.any():
        raise ValueError("no subject found in this photo")
    solid = fill_small_holes(keep)
    keep_image = Image.fromarray((keep * 255).astype(np.uint8))
    # Grow the kept area a little so the main shape's own soft edge survives.
    keep_image = keep_image.filter(ImageFilter.MaxFilter(5)).resize(alpha.size, Image.Resampling.BILINEAR)
    strength = np.asarray(alpha, dtype=np.float32) / 255 * (np.asarray(keep_image, dtype=np.float32) / 255)
    # Inside the subject (shrunk a little, so the edge is left alone) nothing
    # should be see-through: this closes the small holes.
    inside = Image.fromarray((solid * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))
    inside = inside.resize(alpha.size, Image.Resampling.BILINEAR)
    strength = np.maximum(strength, np.asarray(inside, dtype=np.float32) / 255)
    # The model's edge fades slowly from kept to erased. Steepen that fade so
    # less of the old background shows through as a halo.
    strength = np.clip((strength - 0.5) * 3 + 0.5, 0, 1)
    cutout.putalpha(Image.fromarray((strength * 255).astype(np.uint8)))
    return cutout


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def write_caption(sticker: Image.Image, caption: str) -> None:
    """Write `caption` across the bottom of the sticker, as big as fits on one line.

    Dark letters with a thick white edge, like the sticker's own outline, so
    the words stay readable on both light and dark chat backgrounds.
    """
    pen = ImageDraw.Draw(sticker)
    widest = SIZE - 2 * MARGIN
    for size in range(54, 17, -2):
        letters = font(size)
        edge = max(3, size // 8)
        left, top, right, bottom = pen.textbbox((0, 0), caption, font=letters, stroke_width=edge)
        if right - left <= widest and bottom - top <= TEXT_BAND:
            break
    x = (SIZE - (right - left)) // 2 - left
    y = SIZE - MARGIN // 2 - (bottom - top) - top
    pen.text((x, y), caption, font=letters, fill=TEXT_COLOUR, stroke_width=edge, stroke_fill=(255, 255, 255, 255))


def finish(cutout: Image.Image, caption: str = "") -> Image.Image:
    """A cut-out -> 512 x 512 sticker with white outline and margin.

    With a caption, the subject is made a little smaller and moved up so the
    words fit underneath.
    """
    cutout = tidy(cutout)
    box = threshold(cutout.getchannel("A"), 31).getbbox()
    subject = cutout.crop(box)
    # Largest size that still leaves room for outline and margin on every side.
    room = SIZE - 2 * (MARGIN + OUTLINE)
    tall = room - (TEXT_BAND if caption else 0)
    scale = min(room / subject.width, tall / subject.height)
    new_size = (max(1, round(subject.width * scale)), max(1, round(subject.height * scale)))
    subject = subject.resize(new_size, Image.Resampling.LANCZOS)

    placed = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    top_edge = MARGIN + OUTLINE + (tall - subject.height) // 2
    placed.paste(subject, ((SIZE - subject.width) // 2, top_edge))

    # Outline: take the subject's shape, swell it by about OUTLINE pixels, fill
    # it white. Blurring a hard shape and keeping everything above a low level
    # swells it evenly in all directions, which gives rounded corners.
    shape = threshold(placed.getchannel("A"), 127)
    swollen = threshold(shape.filter(ImageFilter.GaussianBlur(OUTLINE * 0.75)), 23)
    swollen = swollen.filter(ImageFilter.GaussianBlur(1))  # smooth the outline's own edge

    sticker = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    white = Image.new("RGBA", (SIZE, SIZE), (255, 255, 255, 255))
    sticker.paste(white, (0, 0), swollen)
    sticker.alpha_composite(placed)
    if caption:
        write_caption(sticker, caption)
    return sticker


def to_webp(sticker: Image.Image) -> bytes:
    """WebP bytes within the size limit: best quality that fits."""
    for quality in (95, 90, 80, 70, 60, 50, 40, 30, 20, 10):
        buffer = io.BytesIO()
        sticker.save(buffer, "WEBP", quality=quality, method=6)
        if buffer.tell() <= MAX_BYTES:
            return buffer.getvalue()
    raise ValueError(f"sticker is over {MAX_BYTES} bytes even at the lowest quality")


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn photos into chat stickers")
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: next to each photo")
    parser.add_argument("--model", type=Path, default=data.ROOT / "runs" / "mix_128" / "best.pt")
    args = parser.parse_args()

    dev = data.device()
    model, size = load_model(args.model, dev)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    for photo in args.photos:
        try:
            with Image.open(photo) as image:
                webp = to_webp(finish(cut_out(model, size, image, dev)))
        except (OSError, ValueError) as problem:
            print(f"skipped {photo}: {problem}")
            continue
        out = (args.out_dir or photo.parent) / f"{photo.stem}_sticker.webp"
        out.write_bytes(webp)
        print(f"saved {out}  ({len(webp) / 1000:.0f} KB)")


if __name__ == "__main__":
    main()
