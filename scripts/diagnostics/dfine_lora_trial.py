"""LoRA against full fine-tuning for teaching D-FINE nano a new kind, on this computer, same conditions.

    PYTHONPATH=. python scripts/diagnostics/dfine_lora_trial.py                 # all ways
    PYTHONPATH=. python scripts/diagnostics/dfine_lora_trial.py lora            # one way

The same small test as scripts/diagnostics/dfine_new_kind.py: 50 photos learned by heart, COCO's boxes
for the 80 kinds together with YuNet's face boxes, 25 passes. What is new here:

  * the LoRA ways. Every trained weight is frozen. Next to each layer a small add-on is trained
    (two thin layers whose product is added to the layer's answer). In the layers that name the
    kinds only the new "face" row learns, so the 80 old rows cannot change at all.
        lora            add-ons on every layer of the finder
        lora-searchers  add-ons only in the part that looks for things and draws boxes (the decoder)
    For comparison, run the same way and marked the same way:
        all             full fine-tuning: every number free (what the Colab runs did)

  * a mark on photos NOT learned from. Learning 50 photos by heart says nothing about forgetting.
    So after each way the finder is also marked on 150 exam photos: how many true sticker-size
    things it still boxes (the 80 kinds), and how many of YuNet's faces it finds there.

This is a small, harsh test (50 photos, learned by heart), so the numbers are not what a real run
would give. It compares the methods with each other under equal conditions, nothing more.
"""
import copy
import json
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import DFineForObjectDetection

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from dfine_new_kind import BATCH, FACE, NAME, PASSES, SIDE, answers, lessons, report, wider  # noqa: E402
from cutout import boxed, data  # noqa: E402
from finder.train_own import listing, overlap  # noqa: E402

RANK, SCALE, UNSEEN = 16, 2.0, 150
KIND_LAYERS = ("enc_score_head", "class_embed", "denoising_class_embed")
late = lambda name: ".decoder." in name or any(part in name for part in ("enc_score_head", "enc_bbox_head", "enc_output", "class_embed", "denoising"))


class LoraLinear(torch.nn.Module):
    """A frozen layer and a small trained add-on: answer = layer(x) + B(A(x)) * scale. B starts at zero, so nothing changes at first."""

    def __init__(self, base: torch.nn.Linear):
        super().__init__()
        self.base = base
        self.down = torch.nn.Linear(base.in_features, RANK, bias=False)
        self.up = torch.nn.Linear(RANK, base.out_features, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * SCALE


class LoraConv(torch.nn.Module):
    def __init__(self, base: torch.nn.Conv2d):
        super().__init__()
        self.base = base
        self.down = torch.nn.Conv2d(base.in_channels, RANK, base.kernel_size, base.stride, base.padding, base.dilation, bias=False)
        self.up = torch.nn.Conv2d(RANK, base.out_channels, 1, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * SCALE


def add_lora(model, where) -> int:
    """Freeze everything, then put an add-on next to every plain layer whose name passes `where`. Returns how many."""
    for p in model.parameters():
        p.requires_grad = False
    wrappers = {}
    for name, module in model.named_modules():
        if any(part in name for part in KIND_LAYERS) or not where(name + "."):
            continue
        if isinstance(module, torch.nn.Linear):
            wrappers[id(module)] = LoraLinear(module)
        elif isinstance(module, torch.nn.Conv2d) and module.groups == 1:
            wrappers[id(module)] = LoraConv(module)
    for parent in list(model.modules()):  # a layer can be reachable from two places: replace it in both
        for attr, child in list(parent.named_children()):
            if id(child) in wrappers and not isinstance(parent, (LoraLinear, LoraConv)):
                setattr(parent, attr, wrappers[id(child)])
    for name, p in model.named_parameters():  # of the layers that name the kinds, only the new row learns
        if any(part in name for part in KIND_LAYERS) and ".base." not in name:
            p.requires_grad = True
            mask = torch.zeros_like(p)
            mask[FACE] = 1
            p.register_hook(lambda grad, mask=mask: grad * mask)
    return len(wrappers)


def unseen() -> list[dict]:
    """150 exam photos: their true sticker-size things, and the faces YuNet found on them (20 px or wider)."""
    notes = json.loads((data.ROOT / "data" / "dfine_faces" / "instances_valface.json").read_text())
    size = {i["id"]: (i["file_name"], i["width"], i["height"]) for i in notes["images"]}
    faces: dict[str, list] = {}
    for a in notes["annotations"]:
        file, W, H = size[a["image_id"]]
        x, y, w, h = a["bbox"]
        faces.setdefault(file, []).append(((x / W, y / H, (x + w) / W, (y + h) / H), min(w, h)))
    out = []
    for item in listing()["exam"][:UNSEEN]:
        with Image.open(boxed.COCO / "val2017" / item["file"]) as opened:
            image = opened.convert("RGB")
        pixels = torch.from_numpy(np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy()).float() / 255
        out.append({"pixels": pixels, "things": [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for cx, cy, w, h, _ in item["boxes"]], "faces": faces.get(item["file"], [])})
    return out


def unseen_report(name: str, model, photos: list[dict], dev) -> None:
    got = answers(model, photos, dev)  # every guess above 0.3
    things = sum(len(p["things"]) for p in photos)
    found = {m: sum(any(k != FACE and s > m and overlap(t, b) >= 0.5 for s, k, b in g) for p, g in zip(photos, got) for t in p["things"]) for m in (0.4, 0.3)}
    wide = [(i, f) for i, p in enumerate(photos) for f, side in p["faces"] if side >= 48]
    every = [(i, f) for i, p in enumerate(photos) for f, _ in p["faces"]]
    hit = lambda group: sum(any(k == FACE and overlap(f, b) >= 0.5 for _, k, b in got[i]) for i, f in group)
    drawn = sum(k == FACE for g in got for _, k, _ in g)
    on_face = sum(k == FACE and any(overlap(f, b) >= 0.5 for f, _ in p["faces"]) for p, g in zip(photos, got) for _, k, b in g)
    print(f"  {name:<34} ON {len(photos)} PHOTOS NOT LEARNED FROM: the 80 kinds found {found[0.4] / things:.1%} at pass mark 0.4, {found[0.3] / things:.1%} at 0.3 (of {things}) | "
          f"faces 48 px+: {hit(wide)} of {len(wide)}; all faces: {hit(every)} of {len(every)}; {drawn} face boxes drawn, {on_face} on a face", flush=True)


def main() -> None:
    ways = sys.argv[1:] or ["all", "lora", "lora-searchers"]
    dev = torch.device("cpu")
    torch.manual_seed(0)
    first = wider(DFineForObjectDetection.from_pretrained(NAME))
    photos, exam = lessons(), unseen()
    print(f"{len(photos)} photos to learn by heart ({sum(len(p['faces']) for p in photos)} faces) | {len(exam)} exam photos to mark on afterwards | {PASSES} passes, {BATCH} photos at a time | LoRA rank {RANK}, scale {SCALE}")
    before = answers(copy.deepcopy(first).to(dev), photos, dev)
    report("before any teaching", before, before, photos)
    unseen_report("before any teaching", copy.deepcopy(first).to(dev), exam, dev)
    for way in ways:
        model = copy.deepcopy(first).to(dev)
        if way == "all":
            for p in model.parameters():
                p.requires_grad = True
            eyes = [p for name, p in model.named_parameters() if not late(name)]
            rest = [p for name, p in model.named_parameters() if late(name)]
            groups, note = [{"params": rest, "lr": 2e-4}, {"params": eyes, "lr": 2e-4}], "every number free, steps 0.0002"
        else:
            count = add_lora(model, late if way == "lora-searchers" else (lambda name: True))
            model.to(dev)
            add_ons = [p for name, p in model.named_parameters() if p.requires_grad and (".down." in name or ".up." in name)]
            rows = [p for name, p in model.named_parameters() if p.requires_grad and not (".down." in name or ".up." in name)]
            # LoRA is trained with larger steps than full fine-tuning, as is usual: its add-ons start at zero and are thin
            groups, note = [{"params": add_ons, "lr": 1e-3}, {"params": rows, "lr": 2e-4}], f"{count} layers given an add-on, steps 0.001; the new row of the naming layers, steps 0.0002"
        numbers = [p for group in groups for p in group["params"]]
        optimiser = torch.optim.AdamW(groups, weight_decay=1e-4)
        rng, started, losses = np.random.default_rng(0), time.perf_counter(), []
        for _ in range(PASSES):
            model.train()
            for module in model.modules():  # as in dfine_new_kind.py: 50 photos must not overwrite the running averages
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
                total += float(out.loss.detach())
            losses.append(total / (len(order) / BATCH))
        spent = time.perf_counter() - started
        trained = sum(p.numel() for p in numbers)
        print(f"way '{way}': {note} | {trained / 1e6:.2f} million numbers trained | loss {losses[0]:.1f} -> {losses[-1]:.1f} | {spent / 60:.1f} min", flush=True)
        report(f"after teaching, way '{way}'", answers(model, photos, dev), before, photos)
        unseen_report(f"after teaching, way '{way}'", model, exam, dev)


if __name__ == "__main__":
    main()
