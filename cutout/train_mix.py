"""Teach one cut-out model from several datasets at once.

    python -m cutout.train_mix --sources pets duts p3m --size 128 --epochs 12
    python -m cutout.train_mix --sources pets duts p3m --size 256 --epochs 4 \
        --start-from runs/mix_128/best.pt --out runs/mix_256

Differences from cutout/train.py (the pets-only version):
  * the model gives one number per pixel, "how much is this the subject",
    instead of choosing between pet, background and border
  * photos from all datasets are shuffled together, so every step practises
    a bit of everything
  * a model trained at 128 pixels can carry on at 256 (--start-from): the
    same numbers work at any photo size
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, mix
from .model import UNet, count_parameters

HELD_BACK = 0.05  # share of each dataset's training photos kept for checking progress


def loss_fn(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """How wrong the guesses are. `target` is subject strength from 0.0 to 1.0.

    Same two views as the pets version: a per-pixel penalty, plus an overlap
    penalty so a small subject in a big photo still counts.
    """
    per_pixel = F.binary_cross_entropy_with_logits(scores, target)
    probs = scores.sigmoid()
    overlap = (probs * target).sum(dim=(1, 2, 3))
    total = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1 - ((2 * overlap + 1) / (total + 1)).mean()
    return per_pixel + dice


def to_device(photos: np.ndarray, strength: np.ndarray, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = data.to_model_input(torch.from_numpy(np.ascontiguousarray(photos)).to(dev))
    y = torch.from_numpy(np.ascontiguousarray(strength)).to(dev).float().div(255).unsqueeze(1)
    return x, y


@torch.no_grad()
def score(model: UNet, photos: np.ndarray, strength: np.ndarray, picks: np.ndarray, dev: torch.device) -> float:
    """Subject IoU over a set of photos: of all pixels that either the model or
    the answer sheet calls subject, the share both agree on.

    Pixels where the answer sheet itself is unsure (a pet's border band, soft
    hair edges) are left out of the count.
    """
    model.eval()
    hits = union = 0
    for start in range(0, len(picks), 64):
        ids = np.sort(picks[start : start + 64])
        x, y = to_device(photos[ids], strength[ids], dev)
        guess = model(x) > 0  # score above 0 means "more likely subject than not"
        sure = (y < 0.25) | (y > 0.75)
        truth = y > 0.75
        hits += (guess & truth & sure).sum().item()
        union += ((guess | truth) & sure).sum().item()
    return hits / max(union, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cut-out model on several datasets")
    parser.add_argument("--sources", nargs="+", default=["pets", "duts", "p3m"], choices=("pets", "duts", "p3m"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="size of each nudge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-from", type=Path, default=None, help="carry on from a saved model")
    parser.add_argument("--limit", type=int, default=None, help="use only this many training photos (quick trial)")
    parser.add_argument("--out", type=Path, default=None, help="where to save (default runs/mix_<size>)")
    args = parser.parse_args()

    out = args.out or data.ROOT / "runs" / f"mix_{args.size}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = data.device()

    # For each dataset: its arrays, and which photos to learn from or hold back.
    sets, train_list, held = [], [], []
    for number, source in enumerate(args.sources):
        photos, strength = mix.load(source, "train", args.size)
        order = np.random.default_rng(args.seed).permutation(len(photos))  # same split on every run
        n_held = max(1, int(len(photos) * HELD_BACK))
        sets.append((photos, strength))
        held.append(order[:n_held])
        train_list += [(number, i) for i in order[n_held:]]
        print(f"{source}: {len(photos) - n_held} to learn from, {n_held} held back", flush=True)
    train = np.array(train_list)
    if args.limit:
        train = train[rng.permutation(len(train))[: args.limit]]

    model = UNet(num_classes=1)
    if args.start_from:
        saved = torch.load(args.start_from, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        print(f"carrying on from {args.start_from} (trained at {saved['size']} px)")
    model.to(dev)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs * steps_per_epoch)
    print(
        f"device {dev} | {count_parameters(model) / 1e6:.2f}M parameters | "
        f"{len(train)} training photos | {args.size} px | {steps_per_epoch} steps per pass",
        flush=True,
    )

    log_path = out / "log.csv"
    with log_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "loss", "val_mean", *(f"val_{s}" for s in args.sources), "seconds"])

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        order = train[rng.permutation(len(train))]
        loss_sum = 0.0
        for step in range(steps_per_epoch):
            chosen = order[step * args.batch : (step + 1) * args.batch]
            photo_parts, strength_parts = [], []
            for number, (photos, strength) in enumerate(sets):
                ids = np.sort(chosen[chosen[:, 0] == number, 1])
                if len(ids):
                    photo_parts.append(photos[ids])
                    strength_parts.append(strength[ids])
            x, y = to_device(np.concatenate(photo_parts), np.concatenate(strength_parts), dev)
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

        vals = [score(model, photos, strength, picks, dev) for (photos, strength), picks in zip(sets, held)]
        mean_val = float(np.mean(vals))
        seconds = time.perf_counter() - started
        mean_loss = loss_sum / steps_per_epoch
        state = {"model": model.state_dict(), "size": args.size, "classes": 1, "epoch": epoch, "val": mean_val}
        torch.save(state, out / "last.pt")
        marker = ""
        if mean_val > best:
            best = mean_val
            torch.save(state, out / "best.pt")
            marker = "  saved"
        per_source = ", ".join(f"{s} {v:.3f}" for s, v in zip(args.sources, vals))
        print(
            f"epoch {epoch:>2}/{args.epochs}  loss {mean_loss:.3f}  val IoU {mean_val:.3f}  ({per_source})  "
            f"{seconds / 60:.1f} min{marker}",
            flush=True,
        )
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{mean_loss:.4f}", f"{mean_val:.4f}", *(f"{v:.4f}" for v in vals), f"{seconds:.1f}"])
    print(f"best val IoU {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
