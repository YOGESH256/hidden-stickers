"""Mark a D-FINE nano trained with the official code on OUR measures, for the 80 kinds and for faces apart.

    python dfine_official_mark.py REPO SETTINGS.yml WEIGHTS.pth NOTES.json PHOTOS_FOLDER

The official code prints one mark over all 81 kinds together. Faces are one kind in 81, so that
mark hardly moves when faces are learned, and it says nothing about what the app would lose. This
prints, for one set of photos:

  the 80 kinds   of the true sticker-size things (at least 1% of the photo and 6% of each side), the
                 share boxed by a guess that is not a face: at the app's pass mark 0.4, and at 0.3
  faces          of the faces in the notes that are 48 pixels or wider (big enough for a head sticker),
                 the share boxed by a face guess; and how many of the face boxes drawn are on a face

A box fits when it overlaps the true box by half or more, whatever name it carries. The faces in our
notes were drawn by YuNet, so the face marks say how well the finder agrees with YuNet.

The last line printed is the same marks as one line of JSON, for a program to read.
"""
import json
import sys
from pathlib import Path

FACE = 80
MIN_SHARE, MIN_SIDE, WIDE_FACE = 0.01, 0.06, 48  # as finder/train_own.py and pipeline/run.py


def overlap(a, b) -> float:
    shared = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    together = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / together if together > 0 else 0.0


def big(b) -> bool:
    return (b[2] - b[0]) * (b[3] - b[1]) >= MIN_SHARE and min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE


def truths_from(notes: dict) -> dict:
    """Per photo number: the true things and faces, boxes as shares of the photo. Crowd blobs are left out."""
    size = {i["id"]: (i["width"], i["height"]) for i in notes["images"]}
    out = {i["id"]: {"things": [], "faces": []} for i in notes["images"]}
    for a in notes["annotations"]:
        if a.get("iscrowd"):
            continue
        W, H = size[a["image_id"]]
        x, y, w, h = a["bbox"]
        box = (x / W, y / H, (x + w) / W, (y + h) / H)
        if a["category_id"] == FACE:
            out[a["image_id"]]["faces"].append((box, min(w, h)))
        elif big(box):
            out[a["image_id"]]["things"].append(box)
    return out


def mark(guesses: dict, truths: dict) -> dict:
    """guesses: per photo number, [(sureness, kind, (left, top, right, bottom) as shares)]."""
    out = {}
    things = sum(len(t["things"]) for t in truths.values())
    wide = sum(side >= WIDE_FACE for t in truths.values() for _, side in t["faces"])
    every = sum(len(t["faces"]) for t in truths.values())
    for m in (0.4, 0.3):
        found = drawn = right = face_found = face_wide = face_drawn = face_right = 0
        for photo, t in truths.items():
            mine = [b for p, k, b in guesses.get(photo, []) if k != FACE and p > m and big(b)]
            faces = [b for p, k, b in guesses.get(photo, []) if k == FACE and p > m]
            found += sum(any(overlap(thing, b) >= 0.5 for b in mine) for thing in t["things"])
            drawn += len(mine)
            right += sum(any(overlap(thing, b) >= 0.5 for thing in t["things"]) for b in mine)
            face_drawn += len(faces)
            face_right += sum(any(overlap(f, b) >= 0.5 for f, _ in t["faces"]) for b in faces)
            for f, side in t["faces"]:
                ok = any(overlap(f, b) >= 0.5 for b in faces)
                face_found += ok
                face_wide += ok and side >= WIDE_FACE
        out[f"kinds_found_{m}"] = found / max(things, 1)
        out[f"kinds_right_{m}"] = right / max(drawn, 1)
        out[f"faces_wide_found_{m}"] = face_wide / max(wide, 1)
        out[f"faces_all_found_{m}"] = face_found / max(every, 1)
        out[f"faces_right_{m}"] = face_right / max(face_drawn, 1)
        out[f"faces_drawn_{m}"] = face_drawn
    out.update(things=things, faces_wide=wide, faces_all=every, photos=len(truths))
    return out


def line(marks: dict) -> str:
    return (f"the 80 kinds: found {marks['kinds_found_0.4']:.1%} at pass mark 0.4 ({marks['kinds_right_0.4']:.0%} of boxes right), {marks['kinds_found_0.3']:.1%} at 0.3 | "
            f"faces 48 px+: {marks['faces_wide_found_0.3']:.0%} at 0.3, {marks['faces_wide_found_0.4']:.0%} at 0.4 (of {marks['faces_wide']}) | "
            f"all faces {marks['faces_all_found_0.3']:.0%} at 0.3 | face boxes at 0.3: {marks['faces_drawn_0.3']}, {marks['faces_right_0.3']:.0%} on a face")


def main() -> None:
    import numpy as np
    import torch
    from PIL import Image

    repo, settings, weights, notes_path, folder = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
    sys.path.insert(0, str(repo))
    from src.core import YAMLConfig

    cfg = YAMLConfig(settings, resume=weights)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    cfg.model.load_state_dict(saved["ema"]["module"] if "ema" in saved else saved["model"])  # the smoothed copy, as the official marking uses
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cfg.model.deploy().to(dev)
    notes = json.loads(Path(notes_path).read_text())
    guesses, images = {}, notes["images"]
    with torch.no_grad():
        for start in range(0, len(images), 16):
            batch = images[start : start + 16]
            pixels = []
            for image in batch:
                with Image.open(folder / image["file_name"]) as opened:
                    pixels.append(np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)))
            x = torch.from_numpy(np.stack(pixels)).to(dev).permute(0, 3, 1, 2).float() / 255
            out = model(x)
            sure, kind = out["pred_logits"].sigmoid().max(dim=-1)
            for image, s, k, b in zip(batch, sure.cpu().tolist(), kind.cpu().tolist(), out["pred_boxes"].cpu().tolist()):
                guesses[image["id"]] = [(p, c, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)) for p, c, (cx, cy, w, h) in zip(s, k, b) if p > 0.25]
    marks = mark(guesses, truths_from(notes))
    print(line(marks))
    print("MARKS " + json.dumps(marks))


if __name__ == "__main__":
    main()
