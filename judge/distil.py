"""A judge of our own for the site, taught by the Mac judge.

    python -m judge.distil collect --stickers 3000     # make stickers, let the Mac judge score them
    python -m judge.distil train                       # teach the small judge

The Mac judge sorts good stickers from bad well, but it looks through
Florence-2's encoder (340 MB), which the site cannot carry. The site judge
looks through our cut-out model's encoder and sorts poorly: that encoder was
taught to separate a thing from its background, not to tell a good sticker
from a bad one.

So the Mac judge becomes a teacher (this is called distillation):

1. collect: run the chain with generous finding over photos, and for every
   sticker save the picture, the Mac judge's score and Florence-2's 768
   describing numbers. No person has to label anything.
2. train: a small network looks at the sticker itself and learns to give the
   teacher's score. It starts from our cut-out model's encoder and, unlike
   the old site judge, every layer is allowed to change. The stickers people
   labelled by hand are used too, with their true answers.

How good it is gets measured on hand-labelled stickers from photos that are
in neither pile it learned from.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from cutout import boxed, data, mix
from cutout.predict import load_model

from .collect import FOLDER, ITEMS, LIST, MORE
from .label import read_labels
from .model import features, on_grey

PILE = FOLDER / "distil"  # part_0000.npz, part_0001.npz, ...
SIZE = 256  # the sticker is shrunk to this before the small judge sees it
CUTTER = data.ROOT / "runs" / "boxed_128" / "best.pt"
TEACHER = data.ROOT / "runs" / "judge" / "judge.pt"
TEACHER_PULL = 0.1  # the pull judge/train.py picked for the Mac judge
OUT = data.ROOT / "runs" / "judge" / "judge_small.pt"
EVERY = 20  # photos per saved part


def labelled_photos() -> set[str]:
    """Photos whose stickers a person has labelled: kept out of the teacher's pile, so they can test the result."""
    with LIST.open() as f:
        return {row["photo"] for row in csv.DictReader(f)}


def photos_to_use(seed: int) -> list[str]:
    """Everyday photos first (COCO's held-back 500, then the extra COCO photos), with some pets and people mixed in."""
    rng = np.random.default_rng(seed)
    used = labelled_photos()
    # The exam list has one row per boxed thing, so a photo is named once per thing in it: take each photo once.
    exam = [str(boxed.COCO / "val2017" / name) for name in sorted({item["file"] for item in json.loads((data.CACHE / "boxed_exam_list.json").read_text())})]
    extra = [str(boxed.COCO / "train2017" / item["file"]) for item in json.loads((boxed.COCO / "more_list.json").read_text())]
    others = [str(p) for source in ("pets", "p3m") for p, _ in mix.pairs(source, "exam")]
    exam = [p for p in exam if p not in used]
    others = [others[i] for i in rng.permutation(len(others))[:150] if others[i] not in used]
    first = exam + others
    first = [first[i] for i in rng.permutation(len(first))]
    return first + [extra[i] for i in rng.permutation(len(extra))]


def small_picture(sticker: Image.Image) -> np.ndarray:
    return np.asarray(on_grey(sticker).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def collect(want: int, seed: int) -> None:
    from finder import own
    from pipeline.run import LONGEST, candidates, load_models

    if not TEACHER.exists():
        raise SystemExit("no Mac judge yet to act as teacher: run  python -m judge.train  first")
    PILE.mkdir(parents=True, exist_ok=True)
    done_photos: set[str] = set()
    for part in sorted(PILE.glob("part_*.npz")):
        done_photos |= set(np.load(part, allow_pickle=False)["done"].tolist())
    have = len(load_pile()["score"]) if done_photos else 0
    print(f"{have} stickers already in the pile, from {len(done_photos)} photos", flush=True)
    if have >= want:
        return
    models = load_models(judge=TEACHER, captions=False)
    models.own_finder, models.generous = own.load(own.DEFAULT, models.dev), True
    todo = list(dict.fromkeys(p for p in photos_to_use(seed) if p not in done_photos))  # each photo once
    batch = {key: [] for key in ("picture", "feature", "score", "sure", "kind", "photo", "done")}
    started, made = time.perf_counter(), 0

    def save() -> None:
        if not batch["done"]:
            return
        np.savez(
            PILE / f"part_{len(list(PILE.glob('part_*.npz'))):04d}.npz",
            picture=np.stack(batch["picture"]) if batch["picture"] else np.zeros((0, SIZE, SIZE, 3), np.uint8),
            feature=np.stack(batch["feature"]) if batch["feature"] else np.zeros((0, 768), np.float32),
            score=np.array(batch["score"], np.float32), sure=np.array(batch["sure"], np.float32),
            kind=np.array(batch["kind"], dtype=str), photo=np.array(batch["photo"], dtype=str), done=np.array(batch["done"], dtype=str),
        )
        for values in batch.values():
            values.clear()

    for n, path in enumerate(todo, start=1):
        with Image.open(path) as opened:
            photo = ImageOps.exif_transpose(opened).convert("RGB")
        photo.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
        found = candidates(photo, models, say=lambda *_: None)
        if found:
            rows = features(models.florence, models.processor, [c.sticker for c in found], models.dev)
            scores = models.judge.score_features(rows)
            for candidate, row, score in zip(found, rows, scores):
                batch["picture"].append(small_picture(candidate.sticker))
                batch["feature"].append(row.astype(np.float32))
                batch["score"].append(float(score))
                batch["sure"].append(candidate.sure)
                batch["kind"].append(candidate.label)
                batch["photo"].append(path)
        batch["done"].append(path)
        made += len(found)
        if n % EVERY == 0:
            save()
            spent = time.perf_counter() - started
            left = (want - have - made) / max(made / spent, 1e-9) / 60
            print(f"photo {n}: {have + made} stickers of {want}, {made / spent * 60:.0f} a minute, about {max(left, 0):.0f} min left", flush=True)
        if have + made >= want:
            break
    save()
    print(f"done: {have + made} stickers in {PILE}")


def load_pile() -> dict[str, np.ndarray]:
    """Every sticker in the pile. A photo that was put through twice counts once: its first run."""
    parts = [np.load(p, allow_pickle=False) for p in sorted(PILE.glob("part_*.npz"))]
    pile = {key: np.concatenate([p[key] for p in parts]) for key in ("picture", "feature", "score", "sure", "kind", "photo")}
    keep, finished, last = np.ones(len(pile["photo"]), bool), set(), None
    for n, photo in enumerate(pile["photo"].tolist()):
        if photo != last and last is not None:
            finished.add(last)  # one photo's stickers sit next to each other; seeing it again later is a repeat
        keep[n] = photo not in finished
        last = photo
    return {key: values[keep] for key, values in pile.items()}


def load_labelled() -> dict[str, np.ndarray]:
    """The hand-labelled stickers, as the small judge sees them, and which pile each is from."""
    labels = read_labels()
    with LIST.open() as f:
        photo_of = {row["id"]: row["photo"] for row in csv.DictReader(f) if row["id"]}
    generous = set()
    if MORE.exists():
        with MORE.open() as f:
            generous = {row["id"] for row in csv.DictReader(f)}
    pictures = np.stack([small_picture(Image.open(ITEMS / f"{name}.webp").convert("RGBA")) for name, _ in labels])
    return {
        "picture": pictures,
        "good": np.array([value for _, value in labels], np.float32),
        "generous": np.array([name in generous for name, _ in labels]),
        "photo": np.array([photo_of[name] for name, _ in labels], dtype=str),
        "name": np.array([name for name, _ in labels], dtype=str),
    }


class SmallJudge(nn.Module):
    """The way down of our cut-out U-Net, then one number: how good is this sticker?

    levels    how many of the U-Net's five levels are kept. The fifth holds
              most of the weights, so 4 gives a much smaller file.
    A second output guesses Florence-2's 768 describing numbers. It is only a
    training aid (768 things to learn from per sticker instead of one) and is
    left out of the file the site loads.
    """

    def __init__(self, down: nn.ModuleList, levels: int = 5):
        super().__init__()
        self.down = nn.ModuleList(list(down)[:levels])
        wide = sum(layer_width(layer) for layer in self.down) * 2
        self.score = nn.Sequential(nn.Dropout(0.3), nn.Linear(wide, 1))
        self.guess = nn.Linear(wide, 768)

    def seen(self, x: torch.Tensor) -> torch.Tensor:
        levels = []
        for i, layer in enumerate(self.down):
            x = layer(x)
            levels.append(torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1))
            if i < len(self.down) - 1:
                x = F.max_pool2d(x, 2)
        return torch.cat(levels, dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen = self.seen(x)
        return self.score(seen)[:, 0], self.guess(seen)


class Small:
    """The trained small judge, usable wherever the chain expects a judge."""

    def __init__(self, model: SmallJudge):
        self.model = model.eval()

    @classmethod
    def load(cls, path: Path, dev: torch.device) -> "Small":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net, _ = load_model(CUTTER, dev)  # only for its shape: every weight is replaced below
        model = SmallJudge(net.down, saved["levels"])
        model.load_state_dict(saved["model"])
        return cls(model.to(dev))

    def score(self, florence, processor, stickers: list[Image.Image], dev: torch.device) -> list[float]:
        """Same call as judge.model.Judge.score; Florence-2 is not used."""
        if not stickers:
            return []
        return [float(v) for v in score_all(self.model, np.stack([small_picture(s) for s in stickers]), dev)]


def layer_width(layer: nn.Module) -> int:
    return [m for m in layer.modules() if isinstance(m, nn.Conv2d)][-1].out_channels


def to_input(pictures: np.ndarray, dev: torch.device) -> torch.Tensor:
    """uint8 pictures -> the 4-layer pictures our encoder reads (4th layer: "all of this is the thing")."""
    rgb = data.to_model_input(torch.from_numpy(np.ascontiguousarray(pictures)).to(dev))
    return torch.cat([rgb, torch.full_like(rgb[:, :1], 2.0)], dim=1)


def vary(pictures: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Free extra variety: mirror half, and nudge brightness a little."""
    out = pictures.copy()
    flip = rng.random(len(out)) < 0.5
    out[flip] = out[flip, :, ::-1]
    gain = rng.uniform(0.9, 1.1, size=(len(out), 1, 1, 1))
    return (out.astype(np.float32) * gain).clip(0, 255).astype(np.uint8)


def order_score(scores: np.ndarray, truth: np.ndarray) -> float:
    """Chance that a good sticker is scored above a bad one: 0.5 is a coin flip, 1.0 is perfect."""
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    good = truth == 1
    return float((ranks[good].sum() - good.sum() * (good.sum() + 1) / 2) / (good.sum() * (~good).sum()))


@torch.no_grad()
def score_all(model: SmallJudge, pictures: np.ndarray, dev: torch.device) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(to_input(pictures[start : start + 64], dev))[0]).cpu().numpy() for start in range(0, len(pictures), 64)]
    return np.concatenate(out)


def describe(name: str, scores: np.ndarray, good: np.ndarray) -> str:
    cut = np.sort(scores[good == 1])[int(round(0.25 * (good == 1).sum()))]  # the cut-off that keeps 75% of the good ones
    kept = scores >= cut
    return (f"{name}: order {order_score(scores, good):.2f}, {((scores >= 0.5) == (good == 1)).mean():.0%} right at 0.5, "
            f"keeping 75% of the good: {int(kept.sum())} kept, {good[kept].mean():.0%} of them good")


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = data.device()
    pile, hand = load_pile(), load_labelled()
    test = hand["generous"] if not args.final else np.zeros(len(hand["good"]), bool)
    # A test photo must not be in the teacher's pile (it can get there when more photos are labelled later).
    clash = np.isin(pile["photo"], hand["photo"][test])
    if clash.any():
        print(f"left out {int(clash.sum())} pile stickers from photos used for testing")
        pile = {key: values[~clash] for key, values in pile.items()}

    # The teacher is fitted here, from the hand labels that are not in the test: a teacher that had
    # seen the test stickers' answers would pass some of them on, and the test would flatter the student.
    # Its scores for the pile are worked out afresh from the saved 768 numbers, so they are never stale.
    from .train import all_features, fit

    rows = all_features(hand["name"].tolist())
    teacher = fit(rows[~test], hand["good"][~test], TEACHER_PULL)
    if test.any():
        print("teacher, on the test stickers it has not seen: " + describe("", teacher.score_features(rows[test]), hand["good"][test])[2:], flush=True)
    pile["score"] = teacher.score_features(pile["feature"]).astype(np.float32)
    pictures = np.concatenate([pile["picture"], hand["picture"][~test]])
    target = np.concatenate([pile["score"], hand["good"][~test]])
    by_hand = np.concatenate([np.zeros(len(pile["score"]), bool), np.ones(int((~test).sum()), bool)])
    hint = np.concatenate([(pile["feature"] - teacher.mean) / teacher.spread, np.zeros((int((~test).sum()), 768), np.float32)]).astype(np.float32)
    print(f"learning from {len(pile['score'])} stickers the teacher scored (it calls {(pile['score'] >= 0.5).mean():.0%} good) "
          f"and {int((~test).sum())} labelled by hand; testing on {int(test.sum())} hand-labelled from other photos", flush=True)

    net, _ = load_model(CUTTER, dev)
    model = SmallJudge(net.down, args.levels).to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(pictures) / args.batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    weight = np.where(by_hand, args.hand_weight, 1.0).astype(np.float32)
    best, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total = time.perf_counter(), 0.0
        order = rng.permutation(len(pictures))
        for start in range(0, len(order), args.batch):
            ids = np.sort(order[start : start + args.batch])
            x = to_input(vary(pictures[ids], rng), dev)
            answer, guess = model(x)
            y, w = torch.from_numpy(target[ids]).to(dev), torch.from_numpy(weight[ids]).to(dev)
            loss = (F.binary_cross_entropy_with_logits(answer, y, reduction="none") * w).mean()
            taught = torch.from_numpy(~by_hand[ids]).to(dev)
            if args.hint and taught.any():
                loss = loss + args.hint * F.smooth_l1_loss(guess[taught], torch.from_numpy(hint[ids]).to(dev)[taught])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(ids)
        line = f"pass {epoch:>2}/{args.epochs}  loss {total / len(pictures):.3f}  {time.perf_counter() - started:.0f} s"
        if test.any():
            scores = score_all(model, hand["picture"][test], dev)
            now = order_score(scores, hand["good"][test])
            line += "  | " + describe("test", scores, hand["good"][test])
        else:
            now = float(epoch)  # nothing held out: keep the last pass
        print(line, flush=True)
        if epoch == args.epochs:  # the last pass is kept: picking the best pass by the test would flatter the result
            best, best_state = now, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "levels": args.levels, "size": SIZE, "order": best, "final": args.final}, out)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="A small judge of our own, taught by the Mac judge")
    sub = parser.add_subparsers(dest="what", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--stickers", type=int, default=3000)
    c.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--levels", type=int, default=5)
    t.add_argument("--hint", type=float, default=1.0, help="how much guessing Florence-2's numbers counts; 0 turns it off")
    t.add_argument("--hand-weight", type=float, default=2.0, help="a hand label counts this many times a teacher's score")
    t.add_argument("--final", action="store_true", help="hold nothing back: learn from every hand label too")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.what == "collect":
        collect(args.stickers, args.seed)
    else:
        train(args)


if __name__ == "__main__":
    main()
