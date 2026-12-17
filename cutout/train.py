"""Teach the cut-out model.

    python -m cutout.train --size 128 --epochs 5

One "epoch" is one pass over all the training photos. Each step of a pass:
  1. take a handful of photos (a batch) and the right answers for them
  2. let the model guess an answer for every pixel
  3. measure how wrong the guesses are (the loss)
  4. nudge every number in the model so the guess would have been less wrong

After each pass the model is scored on photos held back from training, and the
best version so far is saved.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data
from .model import NUM_CLASSES, UNet, count_parameters

CLASS_NAMES = ("pet", "background", "border")


def loss_fn(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """How wrong the guesses are. Two views of the same mistake, added up.

    Cross-entropy checks every pixel on its own. Background is most of the
    pixels, so on its own it would let the thin border class be ignored.
    Dice checks overlap per class, so each class counts the same.
    """
    cross_entropy = F.cross_entropy(scores, target)
    probs = scores.softmax(dim=1)
    truth = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    overlap = (probs * truth).sum(dim=(0, 2, 3))
    total = probs.sum(dim=(0, 2, 3)) + truth.sum(dim=(0, 2, 3))
    dice = 1 - ((2 * overlap + 1) / (total + 1)).mean()
    return cross_entropy + dice


@torch.no_grad()
def score(model: UNet, photos: torch.Tensor, masks: torch.Tensor, dev: torch.device, batch: int = 64) -> dict:
    """IoU per class over a whole set of photos.

    IoU ("intersection over union") for a class: of all pixels that either the
    model or the truth calls that class, the share both agree on. 1.0 is
    perfect. Counted over all pixels of the set at once, not averaged per photo.
    """
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for start in range(0, len(photos), batch):
        x = data.to_model_input(photos[start : start + batch].to(dev))
        guess = model(x).argmax(dim=1).cpu()
        truth = masks[start : start + batch].long()
        pairs = truth.flatten() * NUM_CLASSES + guess.flatten()
        confusion += torch.bincount(pairs, minlength=NUM_CLASSES**2).view(NUM_CLASSES, NUM_CLASSES)
    hits = confusion.diag().float()
    union = confusion.sum(0).float() + confusion.sum(1).float() - hits
    iou = hits / union.clamp(min=1)
    result = {name: iou[i].item() for i, name in enumerate(CLASS_NAMES)}
    result["mean"] = iou.mean().item()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cut-out model on pet photos")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="size of each nudge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="where to save (default runs/pets_<size>)")
    args = parser.parse_args()

    out = args.out or data.ROOT / "runs" / f"pets_{args.size}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = data.device()

    photos, masks = data.load("trainval", args.size)
    train_ids, val_ids = data.train_val_split(len(photos), seed=args.seed)
    val_photos, val_masks = photos[val_ids], masks[val_ids]

    model = UNet().to(dev)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train_ids) / args.batch)
    # Start with big nudges, end with small ones.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs * steps_per_epoch)

    print(
        f"device {dev} | {count_parameters(model) / 1e6:.2f}M parameters | "
        f"{len(train_ids)} training photos, {len(val_ids)} held back | {args.size} px",
        flush=True,
    )
    log_path = out / "log.csv"
    with log_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "loss", "val_mean", *(f"val_{c}" for c in CLASS_NAMES), "seconds"])

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        order = train_ids[torch.randperm(len(train_ids))]
        loss_sum = 0.0
        for step in range(steps_per_epoch):
            ids = order[step * args.batch : (step + 1) * args.batch]
            x = data.to_model_input(photos[ids].to(dev))
            y = masks[ids].long().to(dev)
            if torch.rand(()) < 0.5:  # mirror half the batches: free extra variety
                x, y = x.flip(-1), y.flip(-1)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimiser.step()
            schedule.step()
            loss_sum += loss.item()
        val = score(model, val_photos, val_masks, dev)
        seconds = time.perf_counter() - started
        mean_loss = loss_sum / steps_per_epoch
        marker = ""
        if val["mean"] > best:
            best = val["mean"]
            torch.save({"model": model.state_dict(), "size": args.size, "epoch": epoch, "val": val}, out / "best.pt")
            marker = "  saved"
        print(
            f"epoch {epoch:>2}/{args.epochs}  loss {mean_loss:.3f}  val mean IoU {val['mean']:.3f}  "
            f"(pet {val['pet']:.3f}, background {val['background']:.3f}, border {val['border']:.3f})  "
            f"{seconds:.0f}s{marker}",
            flush=True,
        )
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow(
                [epoch, f"{mean_loss:.4f}", f"{val['mean']:.4f}", *(f"{val[c]:.4f}" for c in CLASS_NAMES), f"{seconds:.1f}"]
            )
    print(f"best val mean IoU {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
