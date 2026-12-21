"""Do a model's eyes hold what a finder needs? A cheap check before any teaching.

    python -m finder.probe ours florence dino

A model first turns a picture into numbers that describe it (its "eyes"), and
answers from those. Teaching our finder to see like a big model only helps it
find things if that model's descriptions say WHERE things are, not only what
is in the picture. Colab run 2 taught it Florence-2's way of seeing; it learned
that and found nothing more.

So before teaching, the eyes are tested on their own:

  1. Freeze them. Describe every photo once and keep the descriptions.
  2. Train only a small answer layer on the descriptions, to mark each thing's
     centre and size on the same grid the description comes on.
  3. Count how many things that finds on the 500 held-back photos.

The answer layer is the same for every set of eyes, so the difference between
two results is the difference between what the two descriptions hold.

    ours        our own finder's deepest layer        14 x 14 squares
    ours-fine   one step up from there                28 x 28
    florence    Florence-2 (taught with words)        14 x 14
    dino        DINOv2 small (taught on pictures)     14 x 14
    dino-fine   the same, shown the photo larger      28 x 28

The marks are lower than the real finder's: a 14 x 14 grid is coarse, and
only one small layer is trained. They are for comparing eyes with each other.
"""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cutout import data

from . import own
from .train_own import HELD_BACK, centre_loss, load, overlap, paths

DINO = "facebook/dinov2-small"


class Ours:
    """Our own finder's descriptions: the bottom of its way down, or one step back up."""

    def __init__(self, dev: torch.device, fine: bool):
        self.model, self.fine, self.dev = own.load(own.DEFAULT, dev), fine, dev

    @torch.no_grad()
    def describe(self, pictures: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(pictures, size=(self.model.size, self.model.size), mode="bilinear", align_corners=False)
        net, skips = self.model.net, []
        for i, layer in enumerate(net.down):
            x = layer(x)
            if i < len(net.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        if self.fine:
            skip = skips.pop()
            x = net.up[0](torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], dim=1))
        return x


class Florence:
    def __init__(self, dev: torch.device):
        from . import teach

        self.eyes = teach.Eyes(dev)

    def describe(self, pictures: torch.Tensor) -> torch.Tensor:
        return self.eyes.describe(pictures)


class Dino:
    """DINOv2: taught on pictures alone, no words. Its squares are 14 pixels wide."""

    def __init__(self, dev: torch.device, fine: bool):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(DINO).to(dev).eval()
        self.side = 392 if fine else 196  # 28 or 14 squares across
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=dev).view(1, 3, 1, 1)
        self.spread = torch.tensor((0.229, 0.224, 0.225), device=dev).view(1, 3, 1, 1)
        self.half = dev.type == "cuda"

    @torch.no_grad()
    def describe(self, pictures: torch.Tensor) -> torch.Tensor:
        shown = F.interpolate(pictures.float() * 0.25 + 0.5, size=(self.side, self.side), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            rows = self.model(pixel_values=(shown - self.mean) / self.spread).last_hidden_state
        squares = rows[:, 1:].float()  # row 0 describes the whole picture; the rest are the squares
        across = self.side // 14
        return squares.transpose(1, 2).reshape(len(pictures), -1, across, across).contiguous()


def eyes_named(name: str, dev: torch.device):
    if name in ("ours", "ours-fine"):
        return Ours(dev, name.endswith("fine"))
    if name == "florence":
        return Florence(dev)
    if name in ("dino", "dino-fine"):
        return Dino(dev, name.endswith("fine"))
    raise SystemExit(f"no eyes called {name}")


def described(eyes, photos: np.ndarray, dev: torch.device) -> torch.Tensor:
    """Every photo's description, kept in 16 bits on the processor: (photos, numbers, squares, squares)."""
    out = []
    for start in range(0, len(photos), 16):  # small batches: a big model at a large picture size needs a lot of memory
        pictures = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos[start : start + 16])).to(dev))
        out.append(eyes.describe(pictures).half().cpu())
    return torch.cat(out)


def marks(boxes: np.ndarray, grid: int) -> tuple[torch.Tensor, torch.Tensor]:
    """COCO's boxes -> one bright-dot grid per photo and the list of true centres (photo, row, column, width, height)."""
    ys, xs = np.mgrid[0:grid, 0:grid]
    heat = np.zeros((len(boxes), grid, grid), dtype=np.float32)
    centres = []
    for n in range(len(boxes)):
        for cx, cy, w, h, kind in boxes[n].tolist():
            if not 0 <= kind < own.COCO:
                continue
            x, y = min(grid - 1, int(cx * grid)), min(grid - 1, int(cy * grid))
            spread = max(0.8, min(w, h) * grid / 6)
            heat[n] = np.maximum(heat[n], np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * spread**2)))
            heat[n, y, x] = 1.0
            centres.append((n, y, x, w, h))
    return torch.from_numpy(heat), torch.tensor(centres, dtype=torch.float32).reshape(-1, 5)


class AnswerLayer(nn.Module):
    """The same small layer for every set of eyes: is a thing centred in this square, and how wide and tall is it?

    Different eyes give numbers of very different sizes, so each number is first
    brought to the same scale (its average and spread over the learning photos).
    """

    def __init__(self, seen: torch.Tensor):
        super().__init__()
        sample = seen[:: max(1, len(seen) // 1000)].float()
        self.register_buffer("mean", sample.mean(dim=(0, 2, 3), keepdim=True))
        self.register_buffer("spread", sample.std(dim=(0, 2, 3), keepdim=True) + 1e-4)
        self.answer = nn.Sequential(nn.Conv2d(seen.shape[1], 256, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(256, 3, 1))
        nn.init.constant_(self.answer[-1].bias[:1], -2.2)  # start out saying "nothing here", which is nearly always true

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.answer((x - self.mean) / self.spread)


@torch.no_grad()
def guesses(layer: nn.Module, seen: torch.Tensor, dev: torch.device, most: int = 30) -> list[list[tuple]]:
    """Per photo: (sureness, left, top, right, bottom), surest first."""
    layer.eval()
    out = []
    for start in range(0, len(seen), 128):
        answer = layer(seen[start : start + 128].to(dev).float())
        sure, sizes = answer[:, 0].sigmoid(), answer[:, 1:3].sigmoid()
        grid = sure.shape[-1]
        peak = (sure == F.max_pool2d(sure[:, None], 3, stride=1, padding=1)[:, 0]) & (sure > 0.02)
        found = [[] for _ in range(len(answer))]
        for n, y, x in torch.nonzero(peak).tolist():
            cx, cy, w, h = (x + 0.5) / grid, (y + 0.5) / grid, sizes[n, 0, y, x].item(), sizes[n, 1, y, x].item()
            found[n].append((sure[n, y, x].item(), max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)))
        out += [sorted(f, reverse=True)[:most] for f in found]
    return out


def score(found: list[list[tuple]], boxes: np.ndarray) -> dict[str, float]:
    """found: of the true things, the share given a right box. With the 5 surest boxes a photo, and at pass mark 0.3."""
    truths = [[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, kind in photo if 0 <= kind < own.COCO] for photo in boxes]
    things = max(sum(len(t) for t in truths), 1)
    out = {}
    for name, pick in (("5", lambda f: f[:5]), ("mark", lambda f: [g for g in f if g[0] > own.PASS_MARK])):
        picked = [[g[1:] for g in pick(f)] for f in found]
        hit = sum(any(overlap(t, g) >= 0.5 for g in gs) for ts, gs in zip(truths, picked) for t in ts)
        right = sum(any(overlap(t, g) >= 0.5 for t in ts) for ts, gs in zip(truths, picked) for g in gs)
        out[f"found {name}"], out[f"right {name}"] = hit / things, right / max(sum(len(g) for g in picked), 1)
    return out


def probe(name: str, sets: dict, args: argparse.Namespace, dev: torch.device) -> dict[str, float]:
    started = time.perf_counter()
    eyes = eyes_named(name, dev)
    seen = {which: described(eyes, photos, dev) for which, (photos, _) in sets.items()}
    del eyes
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    numbers, grid = seen["learn"].shape[1], seen["learn"].shape[-1]
    heat, centres = marks(sets["learn"][1], grid)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    layer = AnswerLayer(seen["learn"]).to(dev)
    optimiser = torch.optim.AdamW(layer.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(heat) / args.batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best, kept = -1.0, None
    for epoch in range(1, args.epochs + 1):
        layer.train()
        order = rng.permutation(len(heat))
        for start in range(0, len(order), args.batch):
            ids = torch.from_numpy(np.sort(order[start : start + args.batch]))
            answer = layer(seen["learn"][ids].to(dev).float())
            # The true centres that fall in this batch, renumbered to their place in it.
            mine = centres[torch.isin(centres[:, 0].long(), ids)]
            place = torch.searchsorted(ids, mine[:, 0].long())
            loss = centre_loss(answer[:, 0], heat[ids].to(dev)) / max(1, len(mine))
            if len(mine):
                y, x = mine[:, 1].long(), mine[:, 2].long()
                loss = loss + 5 * F.l1_loss(answer[place, 1:3, y, x].sigmoid(), mine[:, 3:5].to(dev))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
        held = score(guesses(layer, seen["held"], dev), sets["held"][1])
        both = 2 * held["found 5"] * held["right 5"] / max(held["found 5"] + held["right 5"], 1e-9)
        if both > best:  # the pass is chosen on photos set aside for that, never on the exam
            best, kept = both, {k: v.detach().clone() for k, v in layer.state_dict().items()}
    layer.load_state_dict(kept)
    exam = score(guesses(layer, seen["exam"], dev), sets["exam"][1])
    print(f"{name:<10} {numbers:>4} numbers on a {grid} x {grid} grid | found {exam['found 5']:.0%} with the 5 surest boxes a photo "
          f"({exam['right 5']:.0%} of them right) | at pass mark {own.PASS_MARK}: found {exam['found mark']:.0%}, {exam['right mark']:.0%} right "
          f"| {time.perf_counter() - started:.0f} s", flush=True)
    return exam


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare what different models' eyes hold for finding things")
    parser.add_argument("eyes", nargs="+", choices=("ours", "ours-fine", "florence", "dino", "dino-fine"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="learn from only this many photos (quick trial)")
    args = parser.parse_args()
    dev = data.device()

    photos, boxes = load("train")
    order = np.random.default_rng(0).permutation(len(photos))  # the same photos held back as when the finder was trained
    held, learn = np.sort(order[: max(1, int(len(order) * HELD_BACK))]), np.sort(order[max(1, int(len(order) * HELD_BACK)) :])
    learn_photos, learn_boxes = photos[learn], boxes[learn]
    if paths("more")[0].exists():
        more_photos, more_boxes = load("more")
        learn_photos, learn_boxes = np.concatenate([learn_photos, more_photos[:5000]]), np.concatenate([learn_boxes, more_boxes[:5000]])
    if args.limit:
        learn_photos, learn_boxes = learn_photos[: args.limit], learn_boxes[: args.limit]
    sets = {"learn": (learn_photos, learn_boxes), "held": (photos[held], boxes[held]), "exam": load("exam")}
    print(f"answer layer learns from {len(learn_photos)} photos, its pass is chosen on {len(held)}, the exam is {len(sets['exam'][0])} photos no model of ours has seen", flush=True)
    results = {name: probe(name, sets, args, dev) for name in args.eyes}
    if "ours" in results:
        for name, result in results.items():
            if name != "ours":
                print(f"{name} against ours: {(result['found 5'] - results['ours']['found 5']) * 100:+.0f} points on found (5 surest boxes a photo)")


if __name__ == "__main__":
    main()
