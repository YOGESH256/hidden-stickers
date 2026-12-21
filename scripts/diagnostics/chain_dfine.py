"""The whole-chain check (tools/where_weak.py) with the ready-made finder D-FINE nano in place of our own finder."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import DFineForObjectDetection

from cutout import data
from finder import own

dev = data.device()
dfine = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(dev).eval()
names = dfine.config.id2label
SIDE = int(sys.argv.pop(1)) if len(sys.argv) > 1 else 640
MARK = float(os.environ.get("DFINE_MARK", 0.3))  # its pass mark; another can be tried with DFINE_MARK=0.5


@torch.no_grad()
def find(model, image: Image.Image, dev_, pass_mark: float = own.PASS_MARK, pieces: bool = False) -> list[dict]:
    """One look at the whole photo, at its makers' pass mark, whatever was asked for."""
    x = torch.from_numpy(np.asarray(image.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))).to(dev).permute(2, 0, 1)[None].float() / 255
    out = dfine(pixel_values=x)
    sure, kind = out.logits[0].sigmoid().max(dim=-1)
    found = []
    for p, k, (cx, cy, w, h) in zip(sure.tolist(), kind.tolist(), out.pred_boxes[0].tolist()):
        if p > MARK:
            box = (max(0, round((cx - w / 2) * image.width)), max(0, round((cy - h / 2) * image.height)), min(image.width, round((cx + w / 2) * image.width)), min(image.height, round((cy + h / 2) * image.height)))
            found.append({"box": box, "label": names[k], "sure": p, "kind": k})
    return sorted(found, key=lambda f: f["sure"], reverse=True)


own.find = find
print(f"finder: D-FINE nano, one look at {SIDE} px, pass mark {MARK}", flush=True)
exec((Path(__file__).parent / "where_weak.py").read_text())
