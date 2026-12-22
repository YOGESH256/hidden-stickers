"""Why did the taught finder lose some of the 80 kinds? Three free looks at the same guesses.

    PYTHONPATH=. python scripts/diagnostics/why_lost.py STOCK.onnx TAUGHT.onnx [CACHE.pkl]

Same 713 photos and the same rule for "found" as what_was_lost.py (a box above the pass mark
overlapping the true thing by half or more), with the taught finder held to as many boxes a photo
as the stock one. The three looks:

  1. the fate of every lost thing   is a box still there but less sure, is the box off, or is nothing near?
  2. by how common the kind is      in the 9,065 lesson photos: if a kind seen rarely in the lessons loses
                                    more, the lessons are too few for it
  3. how the sureness moved         for things both finders box, in bands of sureness
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import what_was_lost as base  # noqa: E402

from cutout import data  # noqa: E402

LESSONS = data.ROOT / "data" / "dfine_faces" / "instances_train.json"


def main() -> None:
    stock, taught = sys.argv[1], sys.argv[2]
    cache = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    photos = {}
    for path in base.NOTES:
        notes = json.loads(path.read_text())
        size = {i["id"]: (i["file_name"], i["width"], i["height"]) for i in notes["images"]}
        for file, _, _ in size.values():
            photos[file] = []
        for a in notes["annotations"]:
            file, W, H = size[a["image_id"]]
            x, y, w, h = a["bbox"]
            box = (x / W, y / H, (x + w) / W, (y + h) / H)
            if a["category_id"] != base.FACE and not a.get("iscrowd") and base.big(box):
                photos[file].append((box, a["category_id"]))
    if cache and cache.exists():
        found = pickle.loads(cache.read_bytes())
    else:
        found = {"stock": base.guesses(stock, photos), "taught": base.guesses(taught, photos)}
        if cache:
            cache.write_bytes(pickle.dumps(found))

    lessons = json.loads(LESSONS.read_text())
    seen = Counter(a["category_id"] for a in lessons["annotations"])
    name = {k["id"]: k["name"] for k in lessons["categories"]}

    def fits(file, who, thing, mark):
        """Every guess above the mark as (overlap, sureness, kind), best overlap first."""
        return sorted(((base.overlap(thing, b), p, k) for p, k, b in found[who][file] if p > mark), reverse=True)

    def best(file, who, thing, mark):
        f = fits(file, who, thing, mark)
        return f[0] if f and f[0][0] >= 0.5 else None

    per_photo = lambda who, mark: sum(sum(p > mark and base.big(b) for p, _, b in found[who][f]) for f in photos) / len(photos)
    target = per_photo("stock", 0.4)
    same = min((round(0.30 + 0.005 * n, 3) for n in range(40)), key=lambda m: abs(per_photo("taught", m) - target))
    marks = {"stock": 0.4, "taught": same}
    things = [(f, box, kind) for f, p in photos.items() for box, kind in p]
    print(f"{len(photos)} photos, {len(things)} true sticker-size things | stock at pass mark 0.4, taught at {same} (as many boxes a photo)")

    # 1. the fate of every thing one finder boxes and the other does not
    print("\n1. THE FATE OF THE THINGS ONLY ONE FINDER BOXES")
    for winner, loser in (("stock", "taught"), ("taught", "stock")):
        fate, winner_sure, loser_sure = Counter(), [], []
        for f, box, kind in things:
            a, b = best(f, winner, box, marks[winner]), best(f, loser, box, marks[loser])
            if a is None or b is not None:
                continue
            winner_sure.append(a[1])
            low = fits(f, loser, box, 0.05)
            fitting = [x for x in low if x[0] >= 0.5]
            if fitting:
                sure = max(x[1] for x in fitting)
                loser_sure.append(sure)
                fate["a fitting box is there, sureness within 0.1 of the pass mark"] += sure >= marks[loser] - 0.1
                fate["a fitting box is there, sureness further below the pass mark"] += sure < marks[loser] - 0.1
            elif low and low[0][0] >= 0.3:
                fate["a box is near but fits badly (overlap 0.3 to 0.5)"] += 1
            else:
                fate["no box near at all"] += 1
        n = sum(fate.values())
        print(f"   boxed by {winner} only: {n} things")
        for what, count in fate.most_common():
            print(f"      {count:>3} ({count / n:>4.0%})  in the {loser} finder: {what}")
        print(f"      the {winner} finder's own sureness on these: middle value {np.median(winner_sure):.2f}; {np.mean(np.array(winner_sure) < marks[winner] + 0.1):.0%} of them within 0.1 above its pass mark")

    # 2. by how common the kind is in the lessons
    print("\n2. BY HOW COMMON THE KIND IS IN THE 9,065 LESSON PHOTOS")
    bands = [("person (21,952 boxes in the lessons)", lambda k: k == base.PERSON),
             ("kinds with over 1,000 boxes", lambda k: k != base.PERSON and seen[k] > 1000),
             ("kinds with 400 to 1,000 boxes", lambda k: 400 <= seen[k] <= 1000),
             ("kinds with 200 to 400 boxes", lambda k: 200 <= seen[k] < 400),
             ("kinds with under 200 boxes", lambda k: seen[k] < 200)]
    print(f"   {'':<40} {'kinds':>5} {'things':>7} | {'stock':>6} {'taught':>7} {'change':>7} | {'only stock':>10} {'only taught':>11}")
    for label, belongs in bands:
        n = s = t = only_s = only_t = 0
        for f, box, kind in things:
            if not belongs(kind):
                continue
            a, b = best(f, "stock", box, 0.4), best(f, "taught", box, same)
            n, s, t = n + 1, s + (a is not None), t + (b is not None)
            only_s += a is not None and b is None
            only_t += a is None and b is not None
        kinds = sum(belongs(k) for k in range(80))
        print(f"   {label:<40} {kinds:>5} {n:>7} | {s / n:>6.1%} {t / n:>7.1%} {(t - s) / n * 100:>+7.1f} | {only_s:>10} {only_t:>11}")

    # by size of the thing
    print("\n   BY SIZE OF THE THING (share of the photo)")
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    for label, belongs in (("small, under 5%", lambda b: area(b) < 0.05), ("medium, 5% to 20%", lambda b: 0.05 <= area(b) < 0.2), ("large, over 20%", lambda b: area(b) >= 0.2)):
        rows = [(best(f, "stock", box, 0.4), best(f, "taught", box, same)) for f, box, kind in things if belongs(box)]
        n, s, t = len(rows), sum(a is not None for a, b in rows), sum(b is not None for a, b in rows)
        print(f"   {label:<40} {'':>5} {n:>7} | {s / n:>6.1%} {t / n:>7.1%} {(t - s) / n * 100:>+7.1f} | {sum(a is not None and b is None for a, b in rows):>10} {sum(a is None and b is not None for a, b in rows):>11}")

    # 3. how the sureness moved, for things both box at all (pass mark 0.05), in bands of their average sureness
    print("\n3. HOW THE SURENESS MOVED, for things both finders box when every guess counts")
    def surest(file, who, thing):
        """The sureness of the surest guess that fits this thing (overlap half or more), or None."""
        sure = [p for o, p, k in fits(file, who, thing, 0.05) if o >= 0.5]
        return max(sure) if sure else None

    pairs = []
    for f, box, kind in things:
        a, b = surest(f, "stock", box), surest(f, "taught", box)
        if a is not None and b is not None:
            pairs.append((a, b))
    pairs = np.array(pairs)
    middle, change = pairs.mean(1), pairs[:, 1] - pairs[:, 0]
    print(f"   {'average sureness of the two':<30} {'things':>7} {'taught minus stock':>19} {'spread':>7} {'moved down':>11}")
    for lo, hi in ((0.05, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.7), (0.7, 1.01)):
        pick = (middle >= lo) & (middle < hi)
        print(f"   {f'{lo:.2f} to {min(hi, 1):.2f}':<30} {pick.sum():>7} {change[pick].mean():>+19.3f} {change[pick].std():>7.3f} {np.mean(change[pick] < 0):>11.0%}")
    print(f"   {'all':<30} {len(pairs):>7} {change.mean():>+19.3f} {change.std():>7.3f} {np.mean(change < 0):>11.0%}")
    for lo, hi in ((0.3, 0.4), (0.4, 0.5)):
        print(f"   things whose surest fitting box has sureness {lo} to {hi}: stock {int(((pairs[:, 0] >= lo) & (pairs[:, 0] < hi)).sum())}, taught {int(((pairs[:, 1] >= lo) & (pairs[:, 1] < hi)).sum())}")
    none_s = sum(best(f, "stock", box, 0.05) is None for f, box, kind in things)
    none_t = sum(best(f, "taught", box, 0.05) is None for f, box, kind in things)
    print(f"   things with no fitting box at any sureness: stock {none_s}, taught {none_t}")

    # 4. where the taught finder's boxes go instead: second boxes on a thing that a surer box already has
    print("\n4. WHAT THE BOXES ARE SPENT ON, a photo (sticker-size boxes above the pass mark)")
    print(f"   {'':<8} {'boxes':>6} {'first box on a sticker-size thing':>34} {'a second box on such a thing':>29} {'on something else':>18}")
    for who in ("stock", "taught"):
        total = first = second = 0
        for f, p in photos.items():
            taken = set()
            for sure, kind, b in sorted(found[who][f], reverse=True):
                if sure <= marks[who] or not base.big(b):
                    continue
                total += 1
                hit = [i for i, (thing, _) in enumerate(p) if base.overlap(thing, b) >= 0.5]
                fresh = [i for i in hit if i not in taken]
                if fresh:
                    taken.add(fresh[0])
                    first += 1
                elif hit:
                    second += 1
        n = len(photos)
        print(f"   {who:<8} {total / n:>6.2f} {first / n:>34.2f} {second / n:>29.2f} {(total - first - second) / n:>18.2f}")


if __name__ == "__main__":
    main()
