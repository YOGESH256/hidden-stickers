"""Train the judge from the stickers marked good or bad.

    python -m judge.train

Steps:
1. Read data/judge/labels.csv (made by judge/label.py).
2. Turn every labelled sticker into 768 numbers with the frozen encoder.
   This is the slow part and is saved, so it runs once per sticker.
3. Check how well a scorer learns: hide a fifth of the stickers, train on the
   rest, test on the hidden fifth, and repeat until every sticker has been
   hidden once. That gives an honest accuracy on stickers it did not see.
4. Train one last time on all of them and save runs/judge/judge.pt.
"""

import argparse

import numpy as np
import torch
from PIL import Image

from cutout import data
from finder import find as finder

from .collect import FOLDER, ITEMS
from .label import read_labels
from .model import Judge, features

FEATURES = FOLDER / "features_768.npz"  # sticker id -> its 768 numbers
OUT = data.ROOT / "runs" / "judge" / "judge.pt"
FOLDS = 5
PULLS = (0.01, 0.1, 1.0)  # how hard the weights are pulled towards zero; the best is picked


def all_features(names: list[str]) -> np.ndarray:
    """The 768 numbers for each named sticker, computing only the missing ones."""
    known = dict(np.load(FEATURES)) if FEATURES.exists() else {}
    missing = [name for name in names if name not in known]
    if missing:
        dev = data.device()
        florence, processor = finder.load(dev)
        print(f"reading {len(missing)} stickers with the frozen encoder...")
        for start in range(0, len(missing), 16):
            chunk = missing[start : start + 16]
            stickers = [Image.open(ITEMS / f"{name}.webp").convert("RGBA") for name in chunk]
            for name, row in zip(chunk, features(florence, processor, stickers, dev)):
                known[name] = row
        np.savez(FEATURES, **known)
    return np.stack([known[name] for name in names])


def fit(rows: np.ndarray, good: np.ndarray, pull: float) -> Judge:
    """Find the weights that best separate good from bad on these stickers."""
    mean, spread = rows.mean(0), rows.std(0) + 1e-6
    x = torch.from_numpy((rows - mean) / spread).float()
    y = torch.from_numpy(good).float()
    weights = torch.zeros(x.shape[1], requires_grad=True)
    offset = torch.zeros(1, requires_grad=True)
    # Count a mistake on the rarer answer more, so the judge does not learn to
    # just say whichever answer is more common.
    balance = (1 - y.mean()) / y.mean().clamp(min=1e-6)
    steps = torch.optim.LBFGS([weights, offset], max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        steps.zero_grad()
        wrongness = torch.nn.functional.binary_cross_entropy_with_logits(x @ weights + offset, y, pos_weight=balance)
        total = wrongness + pull * weights.square().sum()
        total.backward()
        return total

    steps.step(loss)
    return Judge(mean, spread, weights.detach().numpy(), float(offset.detach()))


def checked(rows: np.ndarray, good: np.ndarray, pull: float, seed: int) -> tuple[float, float]:
    """(share right, surprise) on stickers hidden during training.

    Surprise is small when the judge is sure and right, large when it is sure
    and wrong: a judge that says 1.00 to a bad sticker is worse than one that
    says 0.60, though both count as one mistake.
    """
    order = np.random.default_rng(seed).permutation(len(rows))
    scores = np.zeros(len(rows))
    for fold in range(FOLDS):
        hidden = order[fold::FOLDS]
        seen = np.setdiff1d(order, hidden)
        scores[hidden] = fit(rows[seen], good[seen], pull).score_features(rows[hidden])
    scores = scores.clip(1e-6, 1 - 1e-6)
    right = float(((scores >= 0.5) == (good == 1)).mean())
    return right, float(-(good * np.log(scores) + (1 - good) * np.log(1 - scores)).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sticker judge")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    labels = read_labels()
    names = [name for name, _ in labels]
    good = np.array([value for _, value in labels])
    n_good = int(good.sum())
    print(f"{len(labels)} labelled stickers: {n_good} good, {len(labels) - n_good} bad")
    if min(n_good, len(labels) - n_good) < 10:
        raise SystemExit("need at least 10 good and 10 bad to train: label some more")

    rows = all_features(names)
    always = max(n_good, len(labels) - n_good) / len(labels)
    print(f"accuracy of always giving the more common answer: {always:.0%}  (the judge must beat this)")
    results = {pull: checked(rows, good, pull, args.seed) for pull in PULLS}
    for pull, (accuracy, surprise) in results.items():
        print(f"  pull {pull}: {accuracy:.0%} right on hidden stickers, surprise {surprise:.2f}")
    # Picked by surprise, not by share right, so the judge does not end up saying 1.00 or 0.00 to everything.
    best = min(results, key=lambda pull: results[pull][1])

    judge = fit(rows, good, best)
    judge.save(OUT, accuracy=results[best][0], labelled=len(labels))
    print(f"saved {OUT}  (pull {best}, {results[best][0]:.0%} right on hidden stickers)")


if __name__ == "__main__":
    main()
