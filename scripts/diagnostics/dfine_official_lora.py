"""LoRA for the official D-FINE training code: teach a new kind while every trained weight stays frozen.

    python dfine_official_lora.py --self-test
    python dfine_official_lora.py merge TRAINED.pth PLAIN.pth          # fold the add-ons into ordinary weights
    python dfine_official_lora.py check REPO SETTINGS.yml WEIGHTS.pth PHOTO.jpg   # on Colab, before any paid training

What full fine-tuning does: every one of the finder's 3.8 million weights is free to change. It
learned faces, and lost about 1.5 points on the 80 kinds it knew (docs/TEACHING_FACES.md).

What this does instead (add(), called from the training code through two environment settings):

  * Every trained weight is frozen.
  * Next to each layer's weight a small add-on is trained: weight used = frozen weight + B x A x scale.
    A and B are thin (rank 16), so the add-on holds few numbers. B starts at zero, so at the first
    step the finder answers exactly as the stock one does.
  * In the layers that name the kinds, only the new kind's row gets a trained part. The 80 old rows
    cannot change at all.
  * The layers that keep running measurements of what flows through them (batch norm) are locked:
    they keep the stock finder's measurements.

The add-ons are put in with PyTorch's "parametrization": the layer keeps its type and its `.weight`,
which is computed from the frozen weight and the add-on each time it is read. So nothing else in the
official code has to know.

A file saved during such a training holds frozen weights and add-ons side by side. merge folds them
into ordinary weights, in the shape every other tool here reads (marking, the browser file).

To switch it on in the official code, one place is changed (src/solver/_solver.py, just before the
model is moved to the graphics card; colab/dfine_faces_lora.ipynb does it):

    if os.environ.get("HS_LORA_RANK"): dfine_official_lora.add(self.model, int(os.environ["HS_LORA_RANK"]))
"""
import math
import sys

import torch
from torch import nn
from torch.nn.utils import parametrize

SCALE = 2.0  # the add-on is multiplied by this: rank 16 with scale 2 is what the Mac trial used
NEW_KIND = 80  # the row of the kind being taught: "face"
KIND_LAYERS = ("enc_score_head", "dec_score_head", "denoising_class_embed")


class LoraWeight(nn.Module):
    """weight used = frozen weight + (B x A), reshaped, x scale."""

    def __init__(self, weight: torch.Tensor, rank: int):
        super().__init__()
        out, fan = weight.shape[0], weight[0].numel()
        rank = max(1, min(rank, out, fan))
        self.lora_A = nn.Parameter(torch.empty(rank, fan))
        self.lora_B = nn.Parameter(torch.zeros(out, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.register_buffer("scale", torch.tensor(SCALE))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + (self.lora_B @ self.lora_A).view(weight.shape).to(weight.dtype) * self.scale


class NewRow(nn.Module):
    """A layer with one row per kind: only the new kind's row gets a trained part. Works for the bias too."""

    def __init__(self, weight: torch.Tensor, row: int):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros_like(weight[row : row + 1]))
        self.register_buffer("row", torch.tensor(row))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        row = int(self.row)
        return torch.cat([weight[:row], weight[row : row + 1] + self.delta.to(weight.dtype), weight[row + 1 :]])


class LockedBatchNorm2d(nn.BatchNorm2d):
    """A batch-norm layer that stays in "use" mode during training: it keeps the measurements it has."""

    def train(self, mode: bool = True):
        return super().train(False)


def add(model: nn.Module, rank: int) -> dict:
    """Freeze `model`, give its layers add-ons, and say what was done."""
    for p in model.parameters():
        p.requires_grad = False
    done = {"layers with an add-on": 0, "naming layers with a new-row part": 0, "norm layers locked": 0}
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.BatchNorm2d):
            module.__class__ = LockedBatchNorm2d
            module.eval()
            done["norm layers locked"] += 1
        elif any(part in name for part in KIND_LAYERS):
            if isinstance(module, (nn.Linear, nn.Embedding)) and module.weight.shape[0] > NEW_KIND:
                parametrize.register_parametrization(module, "weight", NewRow(module.weight, NEW_KIND))
                if getattr(module, "bias", None) is not None:
                    parametrize.register_parametrization(module, "bias", NewRow(module.bias, NEW_KIND))
                done["naming layers with a new-row part"] += 1
        elif isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:  # its own weight; its out_proj is a Linear and is met below
                parametrize.register_parametrization(module, "in_proj_weight", LoraWeight(module.in_proj_weight, rank))
                done["layers with an add-on"] += 1
        elif isinstance(module, (nn.Linear, nn.Conv2d)):
            parametrize.register_parametrization(module, "weight", LoraWeight(module.weight, rank))
            done["layers with an add-on"] += 1
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"LoRA: {done} | {trained / 1e6:.2f} million numbers trained, {frozen / 1e6:.2f} million frozen | rank {rank}, scale {SCALE}", flush=True)
    return done


def merge(state: dict) -> dict:
    """Fold the add-ons of a saved finder into ordinary weights. Works on the saved numbers alone."""
    out, mark = {}, ".parametrizations."
    for key, value in state.items():
        if mark not in key:
            out[key] = value
            continue
        layer, rest = key.split(mark, 1)
        name, part = rest.split(".", 1)
        if part != "original":
            continue  # the add-on's own numbers: used below, not kept
        prefix = f"{layer}{mark}{name}.0."
        if prefix + "lora_A" in state:
            folded = value + (state[prefix + "lora_B"].double() @ state[prefix + "lora_A"].double()).view(value.shape).to(value.dtype) * state[prefix + "scale"].to(value.dtype)
        elif prefix + "delta" in state:
            row = int(state[prefix + "row"])
            folded = value.clone()
            folded[row] = folded[row] + state[prefix + "delta"][0].to(value.dtype)
        else:
            raise SystemExit(f"{key}: frozen weight without a known add-on")
        out[f"{layer}.{name}" if layer else name] = folded
    return out


def self_test() -> None:
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.bn, self.deep = nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.Conv2d(8, 8, 3, padding=1, groups=8)
            self.attn, self.mlp = nn.MultiheadAttention(8, 2, batch_first=True), nn.Linear(8, 8)
            self.enc_score_head, self.denoising_class_embed = nn.Linear(8, 81), nn.Embedding(82, 8)

        def forward(self, x):
            x = self.deep(self.bn(self.conv(x))).flatten(2).transpose(1, 2)
            x = self.mlp(self.attn(x, x, x)[0]) + self.denoising_class_embed.weight[NEW_KIND]
            return self.enc_score_head(x)

    import copy

    torch.manual_seed(0)
    plain, x = Toy().eval(), torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        plain.bn.running_mean.normal_()
        before = plain(x)
    model = copy.deepcopy(plain)
    done = add(model, 4)
    assert done == {"layers with an add-on": 5, "naming layers with a new-row part": 2, "norm layers locked": 1}, done
    with torch.no_grad():
        assert torch.equal(model(x), before), "with fresh add-ons the answers must be exactly the stock ones"
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all(n.endswith(("lora_A", "lora_B", "delta")) for n in names), names
    model.train()
    assert not model.bn.training, "the norm layer must stay locked during training"
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05, weight_decay=0.1)
    head_before, mean_before = model.enc_score_head.weight.detach().clone(), model.bn.running_mean.clone()
    for _ in range(5):
        optimiser.zero_grad()
        model(x).square().mean().backward()
        optimiser.step()
    assert torch.equal(model.bn.running_mean, mean_before), "the norm layer's measurements must not move"
    head_after = model.enc_score_head.weight.detach()
    assert torch.equal(head_after[:NEW_KIND], head_before[:NEW_KIND]), "the 80 old rows must not change at all"
    assert not torch.equal(head_after[NEW_KIND], head_before[NEW_KIND]), "the new row must learn"
    model.eval()
    with torch.no_grad():
        taught = model(x)
        assert not torch.allclose(taught, before), "training must change the answers"
        assert torch.equal(copy.deepcopy(model)(x), taught), "a copy (the smoothed copy is one) must answer the same"
    folded = Toy().eval()
    folded.load_state_dict(merge(model.state_dict()))  # strict: every ordinary weight present, nothing extra
    with torch.no_grad():
        gap = float((folded(x) - taught).abs().max())
    assert gap < 1e-5, gap
    print(f"self-test passed: stock answers at the start, only add-ons train, old rows and norm measurements untouched, a copy agrees, folded weights give the same answers (largest difference {gap:.1e})")


def check(repo: str, settings: str, weights: str, photo: str) -> None:
    """The same proofs on the real finder, as built by the official code."""
    import copy

    import numpy as np
    from PIL import Image

    sys.path.insert(0, repo)
    from src.core import YAMLConfig

    def build():
        cfg = YAMLConfig(settings, resume=weights)
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        return cfg.model

    saved = torch.load(weights, map_location="cpu", weights_only=False)
    stock_state = saved["ema"]["module"] if "ema" in saved else saved["model"]
    with Image.open(photo) as opened:
        x = torch.from_numpy(np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR))).permute(2, 0, 1)[None].float() / 255
    answer = lambda m: torch.cat([m(x)["pred_logits"].flatten(), m(x)["pred_boxes"].flatten()])
    torch.manual_seed(0)
    model = build()
    model.load_state_dict(stock_state)
    model.eval()
    with torch.no_grad():
        stock = answer(model)
        add(model, int(sys.argv[6]) if len(sys.argv) > 6 else 16)
        model.eval()
        start = float((answer(model) - stock).abs().max())
        for name, p in model.named_parameters():  # pretend some training happened
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.002)
        taught = answer(model)
        copied = float((answer(copy.deepcopy(model)) - taught).abs().max())
        model.train()
        locked = not any(m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d))
        folded = build()
        folded.load_state_dict(merge(model.state_dict()))
        folded.eval()
        gap = float((answer(folded) - taught).abs().max())
        browser = float((answer(folded.deploy()) - taught).abs().max())
    print(f"LoRA check on the real finder: with fresh add-ons it differs from stock by {start:.1e} | a copy differs by {copied:.1e} | norm layers locked in training: {locked} | "
          f"after pretend training the answers moved by {float((taught - stock).abs().max()):.2f} | folded weights differ by {gap:.1e}, in browser form by {browser:.1e}")
    moved = float((taught - stock).abs().max())
    # Written so that a "not a number" anywhere fails the check instead of slipping through.
    if not (start <= 1e-4 and copied <= 1e-4 and locked and 0 < moved < 1e6 and gap <= 1e-2 and browser <= 1e-2):
        raise SystemExit("LoRA check FAILED: the add-ons do not behave as they must on this finder")
    print("LoRA check passed")


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif sys.argv[1:2] == ["merge"]:
        saved = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
        part = sys.argv[4] if len(sys.argv) > 4 else "smooth"
        state = merge(saved["ema"]["module"] if part == "smooth" and "ema" in saved else saved["model"])
        torch.save({"model": state, "ema": {"module": state}}, sys.argv[3])
        print(f"folded: {sys.argv[3]} ({len(state)} tensors, pass {saved.get('last_epoch', -1) + 1})")
    elif sys.argv[1:2] == ["check"]:
        check(*sys.argv[2:6])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
