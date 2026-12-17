"""Several datasets in one common form, so one model can learn from all of them.

Each dataset marks "what is the subject" in its own way:

    pets  (Oxford-IIIT Pet)  labels 1 pet, 2 background, 3 border
    duts  (DUTS-TR)          grey picture, white = subject (everyday things)
    p3m   (P3M-10k)          grey picture, white = person, soft at hair edges

Here they all become the same thing: for every pixel a "subject strength"
from 0 (background) to 255 (subject). A pet's border band becomes 128, meaning
"the answer sheet itself is not sure".

    python -m cutout.mix pets duts p3m

shrinks every photo to 256 x 256 once and saves arrays in data/cache. Smaller
sizes are made from those on first use.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from . import data

BASE_SIZE = 256  # everything is stored at this size; smaller sizes are derived from it
DUTS = data.ROOT / "data" / "duts" / "DUTS-TR"
P3M = data.ROOT / "data" / "p3m" / "P3M-10k"

# Pet labels (1 pet, 2 background, 3 border) -> subject strength.
PET_STRENGTH = np.array([0, 255, 0, 128], dtype=np.uint8)


def pairs(source: str, split: str) -> list[tuple[Path, Path]]:
    """(photo file, answer file) for every photo of one dataset split.

    Splits: "train" is what the model learns from. "exam" is a set kept aside
    by the dataset's own authors, used only for the final score (DUTS-TR has
    none here).
    """
    if source == "pets":
        names = data.names("trainval" if split == "train" else "test")
        return [(data.PETS / "images" / f"{n}.jpg", data.PETS / "annotations" / "trimaps" / f"{n}.png") for n in names]
    if source == "duts":
        if split != "train":
            return []
        photos = sorted((DUTS / "DUTS-TR-Image").glob("*.jpg"))
        return [(p, DUTS / "DUTS-TR-Mask" / f"{p.stem}.png") for p in photos]
    if source == "p3m":
        folder = P3M / "train" if split == "train" else P3M / "validation" / "P3M-500-P"
        photos = sorted((folder / "blurred_image").glob("*.jpg"))
        return [(p, folder / "mask" / f"{p.stem}.png") for p in photos]
    raise ValueError(f"unknown dataset {source!r}")


def read_pair(source: str, photo_path: Path, answer_path: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    """One photo and its subject strength, both shrunk to size x size."""
    with Image.open(photo_path) as im:
        im.draft("RGB", (size * 2, size * 2))  # lets JPEG decode big photos at reduced size: much faster
        photo = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
    with Image.open(answer_path) as im:
        if source == "pets":
            labels = np.asarray(im.resize((size, size), Image.Resampling.NEAREST))
            strength = PET_STRENGTH[labels]
        else:
            strength = np.asarray(im.convert("L").resize((size, size), Image.Resampling.BILINEAR))
    return photo, strength


def cache_paths(source: str, split: str, size: int) -> tuple[Path, Path]:
    return data.CACHE / f"mix_{source}_{split}_{size}_photos.npy", data.CACHE / f"mix_{source}_{split}_{size}_strength.npy"


def prepare(source: str) -> None:
    """Shrink one dataset to BASE_SIZE and save it (skipped when already done)."""
    data.CACHE.mkdir(parents=True, exist_ok=True)
    for split in ("train", "exam"):
        todo = pairs(source, split)
        if not todo:
            continue
        photos_path, strength_path = cache_paths(source, split, BASE_SIZE)
        if photos_path.exists() and strength_path.exists():
            print(f"{source} {split}: already prepared ({len(todo)} photos)")
            continue
        missing = [p for pair in todo[:50] for p in pair if not p.exists()]
        if missing:
            raise SystemExit(f"{source} {split}: files not found, e.g. {missing[0]}")
        # Written under a temporary name first, so a run that is interrupted
        # half way never leaves a file that looks complete.
        tmp_photos, tmp_strength = photos_path.with_suffix(".tmp.npy"), strength_path.with_suffix(".tmp.npy")
        photos = np.lib.format.open_memmap(tmp_photos, "w+", np.uint8, (len(todo), BASE_SIZE, BASE_SIZE, 3))
        strength = np.lib.format.open_memmap(tmp_strength, "w+", np.uint8, (len(todo), BASE_SIZE, BASE_SIZE))
        for i, (photo_path, answer_path) in enumerate(todo):
            photos[i], strength[i] = read_pair(source, photo_path, answer_path, BASE_SIZE)
            if (i + 1) % 1000 == 0 or i + 1 == len(todo):
                print(f"{source} {split}: {i + 1}/{len(todo)}", flush=True)
        photos.flush()
        strength.flush()
        del photos, strength
        tmp_photos.rename(photos_path)
        tmp_strength.rename(strength_path)


def load(source: str, split: str, size: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Photos (N, size, size, 3) and strength (N, size, size) of one split, read
    from disk as needed. None when the dataset has no such split."""
    base_photos, base_strength = cache_paths(source, split, BASE_SIZE)
    if not base_photos.exists():
        if not pairs(source, split):
            return None
        raise SystemExit(f"not prepared yet: run  python -m cutout.mix {source}")
    photos_path, strength_path = cache_paths(source, split, size)
    if not photos_path.exists():
        shrink(base_photos, base_strength, photos_path, strength_path, size)
    return np.load(photos_path, mmap_mode="r"), np.load(strength_path, mmap_mode="r")


def shrink(base_photos: Path, base_strength: Path, photos_path: Path, strength_path: Path, size: int) -> None:
    """Make a smaller copy of an already prepared split."""
    if BASE_SIZE % size:
        raise SystemExit(f"size must divide {BASE_SIZE} evenly (for example 128 or 64), got {size}")
    step = BASE_SIZE // size
    big_photos, big_strength = np.load(base_photos, mmap_mode="r"), np.load(base_strength, mmap_mode="r")
    n = len(big_photos)
    tmp_photos, tmp_strength = photos_path.with_suffix(".tmp.npy"), strength_path.with_suffix(".tmp.npy")
    photos = np.lib.format.open_memmap(tmp_photos, "w+", np.uint8, (n, size, size, 3))
    strength = np.lib.format.open_memmap(tmp_strength, "w+", np.uint8, (n, size, size))
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        # Average each step x step block of pixels into one.
        block = big_photos[start:stop].reshape(stop - start, size, step, size, step, 3).mean(axis=(2, 4))
        photos[start:stop] = block.round().astype(np.uint8)
        block = big_strength[start:stop].reshape(stop - start, size, step, size, step).mean(axis=(2, 4))
        strength[start:stop] = block.round().astype(np.uint8)
    photos.flush()
    strength.flush()
    del photos, strength
    tmp_photos.rename(photos_path)
    tmp_strength.rename(strength_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shrink datasets into the common form")
    parser.add_argument("sources", nargs="+", choices=("pets", "duts", "p3m"))
    for name in parser.parse_args().sources:
        prepare(name)
