"""Find where in its photo each sticker was cut from, so the video can lift it off that exact spot.

    python video/place.py runs/video NAME...

Tries sizes and positions near the sticker's box and keeps the one whose colours match the photo best.
Adds "at": [left, top, side] (in photo pixels, of the whole 512 x 512 sticker) to found/NAME/result.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.optimize import minimize

root = Path(sys.argv[1])


def place(job):
    name, s, W = job
    photo = Image.open(root / "photos" / f"{name}.jpg").convert("RGB")
    k = photo.width / W
    photo = np.asarray(photo.filter(ImageFilter.GaussianBlur(1.5)), np.float32)
    art = Image.open(root / "found" / name / s["file"]).convert("RGBA")
    solid = np.asarray(art.getchannel("A").filter(ImageFilter.MinFilter(25)), np.float32) > 250  # leave the white edge out
    colour = np.asarray(art.convert("RGB").filter(ImageFilter.GaussianBlur(1)), np.float32)
    ys, xs = np.nonzero(solid)
    pick = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False)
    ys, xs = ys[pick], xs[pick]
    want = colour[ys, xs]

    def miss(v):
        left, top, side = v
        x, y = left + (xs + .5) * side / 512, top + (ys + .5) * side / 512
        out = (x < 0) | (y < 0) | (x >= photo.shape[1] - 1) | (y >= photo.shape[0] - 1)
        x, y = np.clip(x, 0, photo.shape[1] - 1).astype(int), np.clip(y, 0, photo.shape[0] - 1).astype(int)
        return float(np.where(out, 120, np.abs(photo[y, x] - want).mean(1)).mean())

    x0, y0, x1, y1 = (v * k for v in s["box"])
    cx, cy, big = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    tries = [(miss((cx + dx * big - side / 2, cy + dy * big - side / 2, side)), cx + dx * big - side / 2, cy + dy * big - side / 2, side)
             for side in big * np.linspace(.6, 1.5, 28) for dx in np.linspace(-.25, .25, 15) for dy in np.linspace(-.25, .25, 15)]
    best = min((minimize(miss, t[1:], method="Nelder-Mead", options={"xatol": .1, "fatol": .01}) for t in sorted(tries)[:4]), key=lambda r: r.fun)
    return name, s["file"], [round(float(v) / k, 2) for v in best.x], best.fun


if __name__ == "__main__":
    results = {n: json.loads((root / "found" / n / "result.json").read_text()) for n in sys.argv[2:]}
    with ProcessPoolExecutor(6) as pool:
        for name, file, at, off in pool.map(place, [(n, s, r["width"]) for n, r in results.items() for s in r["stickers"]]):
            next(s for s in results[name]["stickers"] if s["file"] == file)["at"] = at
            print(name, file, at, f"colour difference {off:.1f} of 255")
    for n, r in results.items():
        (root / "found" / n / "result.json").write_text(json.dumps(r, indent=1))
