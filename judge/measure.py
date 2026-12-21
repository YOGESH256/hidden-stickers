"""A judge taught by measurement, not by opinion.

For a photo whose things have been outlined by hand (COCO), a sticker can be
marked exactly: lay our cut-out over the true outline and see how much the two
have in common. That number, the overlap, is 1.0 for a perfect cut-out of a
whole thing, about 0.3 for a pair of legs, 0.0 for a patch of carpet.

Overlap = the area both cover / the area either covers.

The small judge (judge/distil.py's SmallJudge) learns to guess the overlap from
the sticker picture alone. Nobody has to click anything, and there are as many
answers as there are stickers. This is how Mask Scoring R-CNN and Segment
Anything rate their own outlines.

What counts as "a thing" a sticker may show:
  - one outlined thing (a person, a dog);
  - several outlined things it holds most of (a rider on a horse);
  - a head: Florence-2's face box, grown to take in the hair, where it lies on
    an outlined person. COCO has no head outlines, and a head is a fine sticker.

    python -m judge.measure collect --stickers 12000
    python -m judge.measure collect --exam
    python -m judge.measure train
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

from cutout import boxed, data
from cutout.predict import load_model

from .collect import FOLDER
from .distil import CUTTER, SIZE, SmallJudge, order_score, score_all, small_picture, to_input, vary

PILE = FOLDER / "measured"  # train_0000.npz ..., exam_0000.npz ...
OUT = data.ROOT / "runs" / "judge" / "judge_measured.pt"
HELD = 0.5  # a sticker "holds" an outlined thing when it shows at least this share of it
HEAD_ROOM = 0.3  # a face box is grown this much on every side to take in hair, ears and chin
CROWD = 0.3  # a sticker with this share inside a "crowd" blob has no fair answer and is left out
GOOD = 0.5  # overlap from which a sticker counts as good, when a yes/no is needed for reporting
EVERY = 25  # photos per saved part
KEYS = ("picture", "overlap", "whole", "pure", "sure", "kind", "match", "photo")


def photo_lists() -> dict[str, list[Path]]:
    """train: the 5,000 extra COCO photos (the cutter never saw them). exam: the 500 neither model saw."""
    exam = sorted({item["file"] for item in json.loads((data.CACHE / "boxed_exam_list.json").read_text())})
    more = [item["file"] for item in json.loads((boxed.COCO / "more_list.json").read_text())]
    return {"train": [boxed.COCO / "train2017" / name for name in more], "exam": [boxed.COCO / "val2017" / name for name in exam]}


def read_truth(split: str) -> dict[str, dict]:
    """For each photo of the split: its size, every outlined thing, and Florence-2's face boxes."""
    cache = data.CACHE / f"measured_truth_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    files = {p.name for p in photo_lists()[split]}
    listing = boxed.COCO / "annotations" / ("instances_train2017.json" if split == "train" else "instances_val2017.json")
    print(f"reading {listing.name} (once; about a minute for the big one)...", flush=True)
    raw = json.loads(listing.read_text())
    names = {c["id"]: c["name"] for c in raw["categories"]}
    photos = {p["id"]: p for p in raw["images"] if p["file_name"] in files}
    truth = {p["file_name"]: {"width": p["width"], "height": p["height"], "things": [], "faces": []} for p in photos.values()}
    for note in raw["annotations"]:
        photo = photos.get(note["image_id"])
        if photo is not None:
            truth[photo["file_name"]]["things"].append({"kind": names[note["category_id"]], "crowd": bool(note["iscrowd"]), "shape": note["segmentation"]})
    del raw
    teacher = json.loads((boxed.COCO / ("teacher_more.json" if split == "train" else "teacher_exam.json")).read_text())
    for name, found in teacher.items():
        if name in truth:
            truth[name]["faces"] = [item["box"] for item in found if item["label"] == "human face"]
    cache.write_text(json.dumps(truth))
    return truth


def sheet(shape, width: int, height: int) -> np.ndarray:
    """One outlined thing as a yes/no picture of the photo."""
    if isinstance(shape, dict):  # a crowd blob, stored as run lengths down the columns
        counts = shape["counts"]
        if not isinstance(counts, list):
            return np.zeros((height, width), bool)
        flat, at, value = np.zeros(height * width, bool), 0, False
        for run in counts:
            flat[at : at + run] = value
            at, value = at + run, not value
        return flat.reshape((height, width), order="F")
    page = Image.new("L", (width, height), 0)
    pen = ImageDraw.Draw(page)
    for points in shape:
        if len(points) >= 6:
            pen.polygon(list(zip(points[0::2], points[1::2])), fill=255)
    return np.asarray(page) > 0


def targets(entry: dict) -> tuple[list[np.ndarray], list[str], np.ndarray]:
    """Everything in this photo a sticker may rightly show, the name of each, and where crowds are."""
    width, height = entry["width"], entry["height"]
    things, names, crowd = [], [], np.zeros((height, width), bool)
    for thing in entry["things"]:
        page = sheet(thing["shape"], width, height)
        if thing["crowd"]:
            crowd |= page
        elif page.any():
            things.append(page)
            names.append(thing["kind"])
    people = [page for page, name in zip(things, names) if name == "person"]
    for left, top, right, bottom in entry["faces"]:
        dx, dy = (right - left) * HEAD_ROOM, (bottom - top) * HEAD_ROOM
        box = np.zeros((height, width), bool)
        box[max(0, int((top - dy) * height)) : int((bottom + dy) * height) + 1, max(0, int((left - dx) * width)) : int((right + dx) * width) + 1] = True
        face = np.zeros((height, width), bool)
        face[int(top * height) : int(bottom * height) + 1, int(left * width) : int(right * width) + 1] = True
        owners = [person for person in people if (person & face).sum() >= 0.5 * face.sum()]
        if owners:
            head = box & max(owners, key=lambda person: (person & face).sum())
            if head.any():
                things.append(head)
                names.append("head")
    return things, names, crowd


def shown(candidate, photo_size: tuple[int, int]) -> np.ndarray:
    """Which part of the photo the finished sticker shows."""
    from pipeline.run import with_room
    from sticker.make import tidy

    try:
        alpha = tidy(candidate.cut).getchannel("A")
    except ValueError:
        alpha = candidate.cut.getchannel("A")
    whole = Image.new("L", photo_size, 0)
    whole.paste(alpha, with_room(candidate.box, *photo_size)[:2])
    return np.asarray(whole) >= 128


def measure(mask: np.ndarray, things: list[np.ndarray], names: list[str], crowd: np.ndarray) -> dict | None:
    """The sticker's marks against the truth. None when it sits in a crowd and has no fair answer."""
    size = int(mask.sum())
    if size == 0:
        return {"overlap": 0.0, "whole": 0.0, "pure": 0.0, "match": "nothing"}
    if (mask & crowd).sum() >= CROWD * size:
        return None
    best = {"overlap": 0.0, "whole": 0.0, "pure": 0.0, "match": "nothing"}
    held = np.zeros_like(mask)
    held_names = []
    for page, name in zip(things, names):
        shared = int((mask & page).sum())
        if not shared:
            continue
        area = int(page.sum())
        overlap = shared / (size + area - shared)
        if overlap > best["overlap"]:
            best = {"overlap": overlap, "whole": shared / area, "pure": shared / size, "match": name}
        if shared >= HELD * area and name != "head":
            held |= page
            held_names.append(name)
    if len(held_names) > 1:  # several whole things together, like a rider on a horse
        shared = int((mask & held).sum())
        area = int(held.sum())
        overlap = shared / (size + area - shared)
        if overlap > best["overlap"]:
            best = {"overlap": overlap, "whole": shared / area, "pure": shared / size, "match": "+".join(sorted(set(held_names)))}
    return best


def open_photo(path: Path) -> Image.Image:
    from pipeline.run import LONGEST

    with Image.open(path) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    photo.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
    return photo


def load_chain():
    """Our own finder (generous) and our own cutter. Florence-2 is not loaded."""
    from finder import own
    from pipeline.run import CUTTER as newest, Models

    dev = data.device()
    models = Models(dev, None, None)
    models.cutter, models.size = load_model(newest, dev)  # the cutter the chain itself uses
    models.own_finder, models.generous = own.load(own.DEFAULT, dev), True
    return models


def marked(path: Path, entry: dict, models) -> list[tuple]:
    """Every sticker the generous chain makes from this photo, with its marks."""
    from pipeline.run import candidates

    photo = open_photo(path)
    if photo.size != (entry["width"], entry["height"]):
        return []  # the outlines would not line up
    things, names, crowd = targets(entry)
    rows = []
    for candidate in candidates(photo, models, say=lambda *_: None):
        marks = measure(shown(candidate, photo.size), things, names, crowd)
        if marks is not None:
            rows.append((candidate, marks))
    return rows


def collect(split: str, want: int, seed: int) -> None:
    PILE.mkdir(parents=True, exist_ok=True)
    truth = read_truth(split)
    done: set[str] = set()
    have = 0
    for part in sorted(PILE.glob(f"{split}_*.npz")):
        with np.load(part, allow_pickle=False) as saved:
            done |= set(saved["done"].tolist())
            have += len(saved["overlap"])
    print(f"{have} {split} stickers already measured, from {len(done)} photos", flush=True)
    paths = [p for p in photo_lists()[split] if p.name in truth and str(p) not in done]
    if split == "train":
        paths = [paths[i] for i in np.random.default_rng(seed).permutation(len(paths))]
    models = load_chain()
    batch = {key: [] for key in (*KEYS, "done")}
    started, made = time.perf_counter(), 0

    def save() -> None:
        if not batch["done"]:
            return
        np.savez_compressed(
            PILE / f"{split}_{len(list(PILE.glob(f'{split}_*.npz'))):04d}.npz",
            picture=np.stack(batch["picture"]) if batch["picture"] else np.zeros((0, SIZE, SIZE, 3), np.uint8),
            **{key: np.array(batch[key], np.float32) for key in ("overlap", "whole", "pure", "sure")},
            **{key: np.array(batch[key], dtype=str) for key in ("kind", "match", "photo", "done")},
        )
        for values in batch.values():
            values.clear()

    for n, path in enumerate(paths, start=1):
        if have + made >= want:
            break
        for candidate, marks in marked(path, truth[path.name], models):
            batch["picture"].append(small_picture(candidate.sticker))
            for key in ("overlap", "whole", "pure", "match"):
                batch[key].append(marks[key])
            batch["sure"].append(candidate.sure)
            batch["kind"].append(candidate.label)
            batch["photo"].append(str(path))
            made += 1
        batch["done"].append(str(path))
        if n % EVERY == 0:
            save()
            spent = time.perf_counter() - started
            rate = max(made / spent, 1e-9)
            left = (len(paths) - n) * spent / n / 60 if want > 10**8 else (want - have - made) / rate / 60
            print(f"photo {n}: {have + made} stickers, {rate * 60:.0f} a minute, about {max(left, 0):.0f} min left", flush=True)
    save()
    print(f"done: {have + made} {split} stickers in {PILE}")


def load_pile(split: str) -> dict[str, np.ndarray]:
    parts = [np.load(p, allow_pickle=False) for p in sorted(PILE.glob(f"{split}_*.npz"))]
    if not parts:
        raise SystemExit(f"no {split} stickers measured yet: run  python -m judge.measure collect" + (" --exam" if split == "exam" else ""))
    return {key: np.concatenate([p[key] for p in parts]) for key in KEYS}


def report(guess: np.ndarray, truth: np.ndarray) -> str:
    good = (truth >= GOOD).astype(np.float32)
    kept = guess >= np.sort(guess[good == 1])[int(round(0.25 * good.sum()))]  # the cut-off that keeps 75% of the good ones
    return (f"order {order_score(guess, good):.3f} | off by {np.abs(guess - truth).mean():.3f} on average | "
            f"in step {np.corrcoef(guess, truth)[0, 1]:.2f} | keeps {int(kept.sum())}, {good[kept].mean():.0%} of them good")


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = data.device()
    pile, exam = load_pile("train"), load_pile("exam")
    pictures, target = pile["picture"], pile["overlap"].astype(np.float32)
    print(f"learning from {len(target)} measured stickers ({(target >= GOOD).mean():.0%} good, {(target == 0).mean():.0%} show nothing outlined); "
          f"testing on {len(exam['overlap'])} from {len(set(exam['photo'].tolist()))} photos no model of ours has seen ({(exam['overlap'] >= GOOD).mean():.0%} good)", flush=True)
    print("finder's sureness alone, on the test: " + report(exam["sure"], exam["overlap"]), flush=True)

    net, _ = load_model(CUTTER, dev)
    model = SmallJudge(net.down, args.levels).to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(pictures) / args.batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total = time.perf_counter(), 0.0
        order = rng.permutation(len(pictures))
        for start in range(0, len(order), args.batch):
            ids = np.sort(order[start : start + args.batch])
            answer, _ = model(to_input(vary(pictures[ids], rng), dev))
            loss = F.binary_cross_entropy_with_logits(answer, torch.from_numpy(target[ids]).to(dev))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(ids)
        guess = score_all(model, exam["picture"], dev)
        print(f"pass {epoch:>2}/{args.epochs}  loss {total / len(pictures):.3f}  {time.perf_counter() - started:.0f} s  | test: {report(guess, exam['overlap'])}", flush=True)
        # Saved after every pass so a long run can be stopped; the last pass is the one kept, never the best-looking one.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "levels": args.levels, "size": SIZE, "passes": epoch, "measured": True}, args.out)
    print(f"saved {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="A judge taught by measured overlap with true outlines")
    actions = parser.add_subparsers(dest="action", required=True)
    gather = actions.add_parser("collect", help="make stickers from outlined photos and measure each")
    gather.add_argument("--stickers", type=int, default=12000)
    gather.add_argument("--exam", action="store_true", help="the 500 held-back photos instead, all of them")
    gather.add_argument("--seed", type=int, default=0)
    teach = actions.add_parser("train", help="teach the small judge to guess the overlap")
    teach.add_argument("--epochs", type=int, default=6)
    teach.add_argument("--batch", type=int, default=32)
    teach.add_argument("--lr", type=float, default=3e-4)
    teach.add_argument("--levels", type=int, default=5)
    teach.add_argument("--seed", type=int, default=0)
    teach.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.action == "collect":
        collect("exam" if args.exam else "train", 10**9 if args.exam else args.stickers, args.seed)
    else:
        train(args)


if __name__ == "__main__":
    main()
