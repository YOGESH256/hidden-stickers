"""Can D-FINE nano be taught a new kind of thing? A free check on this computer before any real training.

    PYTHONPATH=. python scripts/diagnostics/dfine_new_kind.py            # all three ways
    PYTHONPATH=. python scripts/diagnostics/dfine_new_kind.py names      # one way only

D-FINE nano knows COCO's 80 kinds. This adds an 81st, "face", and teaches the finder 50
photos by heart: COCO's own boxes for the 80 kinds together with face boxes drawn by YuNet
(the small face finder the test app uses now). Learning 50 photos by heart proves nothing
about new photos. It answers a cheaper question first: can our tools train this model at
all, and which parts of it have to be allowed to change for it to learn where faces are?

Three ways, from gentle to full:
  names      only the new "face" row of the layers that name the kind; everything else frozen
  searchers  those layers and the part that looks for things and draws their boxes (the decoder)
  all        every number
  all-gentle every number, but the eyes (the layers before the decoder) in steps a tenth the size

After each: on the 50 photos, how many of YuNet's faces does it box, and are its answers for
the 80 kinds still what they were?
"""
import copy
import json
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import DFineForObjectDetection

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import faces as face_tools  # noqa: E402  (YuNet)
from cutout import boxed, data  # noqa: E402
from finder.train_own import listing, overlap  # noqa: E402

NAME = "ustc-community/dfine-nano-coco"
SIDE, PHOTOS, PASSES, BATCH, FACE = 640, 50, 25, 5, 80
MIN_FACE = 20  # px: YuNet's smaller faces are left out of the lessons


def wider(model: DFineForObjectDetection) -> DFineForObjectDetection:
    """The same finder with room for one more kind. Its 80 trained rows are kept; the new row starts out saying "no"."""
    new = DFineForObjectDetection.from_pretrained(NAME, num_labels=FACE + 1, ignore_mismatched_sizes=True)
    old_state, state = model.state_dict(), new.state_dict()
    for key, old in old_state.items():
        if state[key].shape == old.shape:
            state[key] = old.clone()
        elif "denoising_class_embed" in key:  # one row per kind, then a last row meaning "nothing"
            state[key][:FACE], state[key][FACE], state[key][FACE + 1] = old[:FACE], old[:FACE].mean(0), old[FACE]
        else:  # a layer that gives one score per kind
            state[key][:FACE] = old
            state[key][FACE] = -4.6 if key.endswith("bias") else 0.0  # 0.01 when squashed: "almost surely not a face" to begin with
    new.load_state_dict(state)
    new.config.id2label = {**model.config.id2label, FACE: "face"}
    return new


def lessons() -> list[dict]:
    """50 photos our own finder was trained on (so not exam photos), each with a face YuNet can see."""
    with (boxed.COCO / boxed.OUTLINES).open() as f:
        notes = json.load(f)
    kind_of = {c["id"]: n for n, c in enumerate(sorted(notes["categories"], key=lambda c: c["id"]))}
    by_file = {p["file_name"]: p for p in notes["images"]}
    boxes_of: dict[int, list] = {}
    for note in notes["annotations"]:
        if not note["iscrowd"]:
            boxes_of.setdefault(note["image_id"], []).append(note)
    yunet = ort.InferenceSession(str(face_tools.YUNET), providers=["CPUExecutionProvider"])
    out = []
    for item in listing()["train"]:
        with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
            image = opened.convert("RGB")
        W, H = image.size
        faces = [b for _, b in face_tools.yunet_faces(yunet, image, 0.7) if min((b[2] - b[0]) * W, (b[3] - b[1]) * H) >= MIN_FACE]
        if not faces:
            continue
        kinds, boxes = [], []
        for note in boxes_of.get(by_file[item["file"]]["id"], []):
            x, y, w, h = note["bbox"]
            if w > 1 and h > 1:
                kinds.append(kind_of[note["category_id"]])
                boxes.append(((x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
        for l, t, r, b in faces:
            kinds.append(FACE)
            boxes.append(((l + r) / 2, (t + b) / 2, r - l, b - t))
        pixels = torch.from_numpy(np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy()).float() / 255
        out.append({"file": item["file"], "pixels": pixels, "faces": faces, "labels": {"class_labels": torch.tensor(kinds), "boxes": torch.tensor(boxes, dtype=torch.float32).clamp(0, 1)}})
        if len(out) == PHOTOS:
            break
    return out


@torch.no_grad()
def answers(model, photos: list[dict], dev) -> list[list[tuple]]:
    """Per photo: (sureness, kind, (left, top, right, bottom)) for every guess above 0.3."""
    model.eval()
    out = []
    for start in range(0, len(photos), 10):
        got = model(pixel_values=torch.stack([p["pixels"] for p in photos[start : start + 10]]).to(dev))
        sure, kind = got.logits.sigmoid().max(dim=-1)
        for s, k, b in zip(sure.cpu(), kind.cpu(), got.pred_boxes.cpu()):
            out.append([(float(p), int(c), (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))) for p, c, (cx, cy, w, h) in zip(s, k, b) if p > 0.3])
    return out


def report(name: str, now: list[list[tuple]], before: list[list[tuple]], photos: list[dict]) -> None:
    faces = sum(len(p["faces"]) for p in photos)
    found = sum(any(k == FACE and overlap(f, b) >= 0.5 for _, k, b in guesses) for p, guesses in zip(photos, now) for f in p["faces"])
    face_boxes = sum(k == FACE for guesses in now for _, k, _ in guesses)
    on_face = sum(k == FACE and any(overlap(f, b) >= 0.5 for f in p["faces"]) for p, guesses in zip(photos, now) for _, k, b in guesses)
    # The 80 kinds, marked against COCO's own boxes on these photos (the truth), not against what the finder said before:
    # a finder that learns photos by heart stops drawing its spare guesses, which is not forgetting.
    truths = [(i, int(k), (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))) for i, p in enumerate(photos) for k, (cx, cy, w, h) in zip(p["labels"]["class_labels"], p["labels"]["boxes"]) if int(k) != FACE]
    hit = lambda answers: sum(any(k2 == k and overlap(b, b2) >= 0.5 for _, k2, b2 in answers[i]) for i, k, b in truths)
    things = sum(k != FACE for guesses in now for _, k, _ in guesses)
    right = sum(k != FACE and any(i2 == i and k2 == k and overlap(b, b2) >= 0.5 for i2, k2, b2 in truths) for i, guesses in enumerate(now) for _, k, b in guesses)
    print(f"  {name:<34} faces boxed: {found} of {faces} ({found / faces:.0%}); {face_boxes} face boxes drawn, {on_face} of them on a face | "
          f"the 80 kinds: {hit(now)} of {len(truths)} of COCO's boxes found with the right name ({hit(now) / len(truths):.0%}; before teaching {hit(before)}), {things} boxes drawn, {right} of them right", flush=True)


def free(model, way: str) -> list:
    """Which numbers may change. Returns them, and makes sure only the new row moves when way is "names"."""
    kind_layers = ("enc_score_head", "class_embed", "denoising_class_embed")
    for name, p in model.named_parameters():
        p.requires_grad = way in ("all", "all-gentle") or any(part in name for part in kind_layers) or (way == "searchers" and (".decoder." in name or "enc_bbox_head" in name or "enc_output" in name))
    if way == "names":
        for name, p in model.named_parameters():
            if p.requires_grad:  # of a layer that names the kinds, only the new row learns
                mask = torch.zeros_like(p)
                mask[FACE] = 1
                p.register_hook(lambda grad, mask=mask: grad * mask)
    return [p for p in model.parameters() if p.requires_grad]


def main() -> None:
    ways = sys.argv[1:] or ["names", "searchers", "all", "all-gentle"]
    dev = torch.device("cpu")  # on this Mac the processor trains this model about 4 times faster than the graphics chip, which lacks some of its steps
    torch.manual_seed(0)
    first = wider(DFineForObjectDetection.from_pretrained(NAME))
    photos = lessons()
    print(f"{len(photos)} photos to learn by heart, {sum(len(p['faces']) for p in photos)} faces on them (YuNet's, {MIN_FACE} px or wider), "
          f"{sum(int((p['labels']['class_labels'] != FACE).sum()) for p in photos)} COCO boxes | {PASSES} passes, {BATCH} photos at a time | on {dev}")
    before = answers(copy.deepcopy(first).to(dev), photos, dev)
    report("before any teaching", before, before, photos)
    for way in ways:
        model = copy.deepcopy(first).to(dev)
        numbers = free(model, way)
        late = lambda name: ".decoder." in name or any(part in name for part in ("enc_score_head", "enc_bbox_head", "enc_output", "class_embed", "denoising"))
        eyes = [p for name, p in model.named_parameters() if p.requires_grad and not late(name)]
        rest = [p for name, p in model.named_parameters() if p.requires_grad and late(name)]
        optimiser = torch.optim.AdamW([{"params": rest, "lr": 2e-4}, {"params": eyes, "lr": 2e-5 if way == "all-gentle" else 2e-4}], weight_decay=1e-4)
        rng, started, losses = np.random.default_rng(0), time.perf_counter(), []
        for epoch in range(PASSES):
            model.train()
            for module in model.modules():  # the model's running averages were set on 118,000 photos: 50 must not overwrite them
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
            order, total = rng.permutation(len(photos)), 0.0
            for start in range(0, len(order), BATCH):
                batch = [photos[i] for i in order[start : start + BATCH]]
                out = model(pixel_values=torch.stack([p["pixels"] for p in batch]).to(dev), labels=[{k: v.to(dev) for k, v in p["labels"].items()} for p in batch])
                optimiser.zero_grad(set_to_none=True)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(numbers, 0.1)
                optimiser.step()
                total += float(out.loss)
            losses.append(total / (len(order) / BATCH))
        spent = time.perf_counter() - started
        print(f"way '{way}': {sum(p.numel() for p in numbers) / 1e6:.2f} million numbers free to change | loss {losses[0]:.1f} -> {losses[-1]:.1f} | {spent / 60:.1f} min ({spent / (PASSES * len(photos)) * 1000:.0f} ms a photo)")
        report(f"after teaching, way '{way}'", answers(model, photos, dev), before, photos)


if __name__ == "__main__":
    main()
