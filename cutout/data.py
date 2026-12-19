"""Pet dataset: unpack it, shrink it once, and hand out batches.

The Oxford-IIIT Pet dataset gives, for every photo, a "trimap": a picture of
the same size where each pixel is 1 (pet), 2 (background) or 3 (border, the
uncertain band along the outline). We store them as 0, 1, 2.

Photos come in many sizes. Shrinking each one again on every pass would waste
most of the training time, so `prepare` shrinks them all once and saves the
result as plain arrays in data/cache. Training then reads those.

    python -m cutout.data --size 128
"""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "data" / "downloads"
PETS = ROOT / "data" / "pets"
CACHE = ROOT / "data" / "cache"

# The official lists: which photos are for training and which are for the final test.
SPLITS = {"trainval": "annotations/trainval.txt", "test": "annotations/test.txt"}


def device() -> torch.device:
    """A graphics card when there is one (Nvidia's on a rented machine, the Mac's own), otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def extract() -> None:
    """Unpack the two downloaded archives into data/pets (skipped when done)."""
    for name, marker in (("annotations.tar.gz", "annotations"), ("images.tar.gz", "images")):
        if (PETS / marker).is_dir():
            continue
        archive = DOWNLOADS / name
        if not archive.exists():
            raise SystemExit(f"missing {archive}: download the dataset first (see README)")
        print(f"unpacking {name} ...", flush=True)
        PETS.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            # filter="data": refuse anything that is not a plain file inside PETS.
            tar.extractall(PETS, filter="data")


def names(split: str) -> list[str]:
    """Photo names of one split, in the dataset's own order."""
    lines = (PETS / SPLITS[split]).read_text().splitlines()
    return [line.split()[0] for line in lines if line.strip()]


def cache_paths(split: str, size: int) -> tuple[Path, Path]:
    return CACHE / f"pets_{split}_{size}_photos.npy", CACHE / f"pets_{split}_{size}_masks.npy"


def prepare(size: int) -> None:
    """Shrink every photo and trimap to size x size and save them as arrays."""
    extract()
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        photos_path, masks_path = cache_paths(split, size)
        if photos_path.exists() and masks_path.exists():
            print(f"{split}: already prepared at {size} px")
            continue
        todo = names(split)
        photos = np.lib.format.open_memmap(photos_path, "w+", np.uint8, (len(todo), size, size, 3))
        masks = np.lib.format.open_memmap(masks_path, "w+", np.uint8, (len(todo), size, size))
        for i, name in enumerate(todo):
            with Image.open(PETS / "images" / f"{name}.jpg") as im:
                photos[i] = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
            with Image.open(PETS / "annotations" / "trimaps" / f"{name}.png") as im:
                # NEAREST: a label must stay 1, 2 or 3, never an in-between blend.
                trimap = np.asarray(im.resize((size, size), Image.Resampling.NEAREST))
            if trimap.min() < 1 or trimap.max() > 3:
                raise ValueError(f"{name}: unexpected trimap values {np.unique(trimap)}")
            masks[i] = trimap - 1  # 1,2,3 -> 0 pet, 1 background, 2 border
            if (i + 1) % 500 == 0 or i + 1 == len(todo):
                print(f"{split}: {i + 1}/{len(todo)}", flush=True)
        photos.flush()
        masks.flush()


def load(split: str, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Photos as (N, size, size, 3) and masks as (N, size, size), both small integers."""
    photos_path, masks_path = cache_paths(split, size)
    if not photos_path.exists():
        raise SystemExit(f"not prepared yet: run  python -m cutout.data --size {size}")
    return torch.from_numpy(np.load(photos_path)), torch.from_numpy(np.load(masks_path))


def train_val_split(n: int, val_share: float = 0.1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Set aside a slice of the training photos to check progress on.

    The official test photos stay untouched until the very end, so the final
    score is on photos that never influenced any choice.
    """
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = int(n * val_share)
    return order[n_val:], order[:n_val]


def to_model_input(photos: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) integers 0..255 -> (N, 3, H, W) decimals centred on zero."""
    x = photos.permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.25


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unpack and shrink the pet dataset")
    parser.add_argument("--size", type=int, default=128, help="width and height in pixels")
    prepare(parser.parse_args().size)
