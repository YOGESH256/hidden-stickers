"""Teach the cut-out model to cut only the thing inside a box.

    python -m cutout.boxed                                  # build the examples, once
    python -m cutout.train_boxed --start-from runs/mix_128/best.pt

    python -m cutout.boxed --wobble                         # examples with boxes moved the way our finder moves them
    python -m cutout.train_boxed --wobble --start-from runs/boxed_128/best.pt --out runs/boxed_128_wobble --epochs 5 --lr 3e-4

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


class Examples:
    """One or more piles of examples, numbered straight through: pile 0's first, then pile 1's, ..."""

    def __init__(self, piles: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
        self.piles = piles
        self.starts = np.cumsum([0] + [len(pile[0]) for pile in piles])

    def __len__(self) -> int:
        return int(self.starts[-1])

    def take(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Photos, box layers and answers for these numbers (sorted)."""
        got = []
        for pile, start, end in zip(self.piles, self.starts[:-1], self.starts[1:]):
            mine = ids[(ids >= start) & (ids < end)] - start
            if len(mine):
                got.append(tuple(part[mine] for part in pile))
        return tuple(np.concatenate([g[k] for g in got]) for k in range(3))


@torch.no_grad()
def score(model: UNet, examples: Examples, picks: np.ndarray, dev: torch.device) -> float:
    """Average IoU per example: of the pixels that either the model or the
    answer calls "the thing", the share both agree on. 1.0 is perfect.

    Averaged per example (not pooled over all pixels) so that a small thing
    counts as much as a big one.
    """
    model.eval()
    total = 0.0
    for start in range(0, len(picks), 64):
        photos, boxes, strength = examples.take(np.sort(picks[start : start + 64]))
        guess = model(to_input(photos, boxes, dev)) > 0
        truth = to_target(strength, dev) > 0.5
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
    parser.add_argument("--wobble", action="store_true", help="also learn from boxes moved the way our finder moves them (python -m cutout.boxed --wobble first)")
    parser.add_argument("--out", type=Path, default=data.ROOT / "runs" / "boxed_128")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = data.device()

    exact = boxed.load("train")
    things = len(exact[0])
    order = np.random.default_rng(args.seed).permutation(things)  # same split on every run
    n_held = max(1, int(len(order) * HELD_BACK))
    held, train = order[:n_held], order[n_held:]
    examples = Examples([exact] + ([boxed.load("wobble_train")] if args.wobble else []))
    # The wobbly pile holds copies of the same things, in the same order, one copy after the other:
    # a thing held back is held back in every copy, so the check stays on things never learned from.
    held_wobbly = np.concatenate([held + things * copy for copy in range(1, len(examples) // things)]) if args.wobble else held[:0]
    train = np.concatenate([train + things * copy for copy in range(len(examples) // things)])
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
    def check() -> str:
        text = f"val IoU {score(model, examples, held, dev):.3f}"
        return text + (f", with wobbly boxes {score(model, examples, held_wobbly, dev):.3f}" if args.wobble else "")

    print(f"before any training: {check()}", flush=True)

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
            photos, boxes, strength = examples.take(np.sort(shuffled[step * args.batch : (step + 1) * args.batch]))
            x = to_input(photos, boxes, dev)
            y = to_target(strength, dev)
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

        # With wobbly boxes the model is kept for how it does on those: that is what real use looks like.
        val_exact = score(model, examples, held, dev)
        val = score(model, examples, held_wobbly, dev) if args.wobble else val_exact
        seconds = time.perf_counter() - started
        mean_loss = loss_sum / steps_per_epoch
        state = {"model": model.state_dict(), "size": boxed.SIZE, "classes": 1, "inputs": 4, "epoch": epoch, "val": val}
        torch.save(state, args.out / "last.pt")
        marker = ""
        if val > best:
            best = val
            torch.save(state, args.out / "best.pt")
            marker = "  saved"
        shown = f"val IoU {val_exact:.3f}, with wobbly boxes {val:.3f}" if args.wobble else f"val IoU {val:.3f}"
        print(f"epoch {epoch:>2}/{args.epochs}  loss {mean_loss:.3f}  {shown}  {seconds / 60:.1f} min{marker}", flush=True)
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{mean_loss:.4f}", f"{val:.4f}", f"{seconds:.1f}"])
    print(f"best val IoU {best:.3f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
