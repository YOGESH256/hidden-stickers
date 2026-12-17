"""Teach the cut-out model to cut only the thing inside a box.

    python -m cutout.boxed                                  # build the examples, once
    python -m cutout.train_boxed --start-from runs/mix_128/best.pt

Same U-Net, same loss and same training loop as train_mix.py. Two changes:

  * the model gets 4 numbers per pixel instead of 3: red, green, blue, and
    "is this pixel inside the box?"
  * the right answer is one thing's outline, even when other things in the
    picture stand out just as much

--start-from carries on from a model trained without boxes. Everything it
already knows about edges and textures is kept; the weights for the new 4th
input start at zero, so at first it behaves exactly as before and then
learns to use the box.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import boxed, data
from .model import UNet, count_parameters
from .train_mix import loss_fn

HELD_BACK = 0.05  # share of the training examples kept for checking progress
FIRST_LAYER = "down.0.0.weight"  # the one layer whose shape depends on the number of inputs


def to_input(photos: np.ndarray, boxes: np.ndarray, dev: torch.device) -> torch.Tensor:
    """Photo and box layer stacked into the 4-layer picture the model reads."""
    rgb = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos)).to(dev))
    box = torch.from_numpy(np.ascontiguousarray(boxes)).to(dev).float().div(255).unsqueeze(1)
    return torch.cat([rgb, (box - 0.5) / 0.25], dim=1)  # box layer on the same scale as the colours


def to_target(strength: np.ndarray, dev: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(strength)).to(dev).float().div(255).unsqueeze(1)


@torch.no_grad()
def score(model: UNet, parts: tuple[np.ndarray, np.ndarray, np.ndarray], picks: np.ndarray, dev: torch.device) -> float:
    """Average IoU per example: of the pixels that either the model or the
    answer calls "the thing", the share both agree on. 1.0 is perfect.

    Averaged per example (not pooled over all pixels) so that a small thing
    counts as much as a big one.
    """
    model.eval()
    photos, boxes, strength = parts
    total = 0.0
    for start in range(0, len(picks), 64):
        ids = np.sort(picks[start : start + 64])
        guess = model(to_input(photos[ids], boxes[ids], dev)) > 0
        truth = to_target(strength[ids], dev) > 0.5
        hits = (guess & truth).sum(dim=(1, 2, 3)).float()
        union = (guess | truth).sum(dim=(1, 2, 3)).float().clamp(min=1)
        total += (hits / union).sum().item()
    return total / max(len(picks), 1)


def widen_first_layer(saved: dict) -> dict:
    """Make a 3-input model's numbers fit a 4-input model.

    Only the very first layer looks at the inputs. Its weights for red, green
    and blue are kept, and weights for the new box input are added as zeros.
    """
    old = saved[FIRST_LAYER]
    if old.shape[1] == 4:
        return saved
    new = torch.zeros(old.shape[0], 4, *old.shape[2:])
    new[:, :3] = old
    return {**saved, FIRST_LAYER: new}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the box-aware cut-out model")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="size of each nudge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-from", type=Path, default=None, help="carry on from a saved model")
    parser.add_argument("--limit", type=int, default=None, help="use only this many examples (quick trial)")
    parser.add_argument("--out", type=Path, default=data.ROOT / "runs" / "boxed_128")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = data.device()

    parts = boxed.load("train")
    order = np.random.default_rng(args.seed).permutation(len(parts[0]))  # same split on every run
    n_held = max(1, int(len(order) * HELD_BACK))
    held, train = order[:n_held], order[n_held:]
    if args.limit:
        train = train[: args.limit]

    model = UNet(num_classes=1, inputs=4)
    if args.start_from:
        saved = torch.load(args.start_from, map_location="cpu", weights_only=True)
        model.load_state_dict(widen_first_layer(saved["model"]))
        print(f"carrying on from {args.start_from}")
    model.to(dev)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs * steps_per_epoch)
    print(
        f"device {dev} | {count_parameters(model) / 1e6:.2f}M parameters | {len(train)} examples to learn from, "
        f"{n_held} held back | {boxed.SIZE} px | {steps_per_epoch} steps per pass",
        flush=True,
    )
    print(f"before any training: val IoU {score(model, parts, held, dev):.3f}", flush=True)

    log_path = args.out / "log.csv"
    with log_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "loss", "val", "seconds"])

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        shuffled = train[rng.permutation(len(train))]
        loss_sum = 0.0
        for step in range(steps_per_epoch):
            ids = np.sort(shuffled[step * args.batch : (step + 1) * args.batch])
            x = to_input(parts[0][ids], parts[1][ids], dev)
            y = to_target(parts[2][ids], dev)
            if torch.rand(()) < 0.5:  # mirror half the batches: free extra variety
                x, y = x.flip(-1), y.flip(-1)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimiser.step()
            schedule.step()
            loss_sum += loss.item()
            if (step + 1) % 200 == 0:
                done = (step + 1) / steps_per_epoch
                spent = time.perf_counter() - started
                print(f"  pass {epoch}: {done:.0%} done, {spent / done * (1 - done) / 60:.0f} min left in this pass", flush=True)

        val = score(model, parts, held, dev)
        seconds = time.perf_counter() - started
        mean_loss = loss_sum / steps_per_epoch
        state = {"model": model.state_dict(), "size": boxed.SIZE, "classes": 1, "inputs": 4, "epoch": epoch, "val": val}
        torch.save(state, args.out / "last.pt")
        marker = ""
        if val > best:
            best = val
            torch.save(state, args.out / "best.pt")
            marker = "  saved"
        print(f"epoch {epoch:>2}/{args.epochs}  loss {mean_loss:.3f}  val IoU {val:.3f}  {seconds / 60:.1f} min{marker}", flush=True)
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{mean_loss:.4f}", f"{val:.4f}", f"{seconds:.1f}"])
    print(f"best val IoU {best:.3f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
