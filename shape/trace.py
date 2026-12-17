"""Trace the exact shape of one boxed thing (ready-made model: SAM).

    python -m shape.trace photo.jpg 26 318 478 1043     # left top right bottom

Our own cut-out model answers "what stands out in this picture?". That is not
enough when two things touch: for two friends on one bike it keeps both, every
time, whichever of them the box was drawn for.

SAM (Segment Anything, from Meta, 94 million parameters, Apache-2.0 licence)
answers a different question: "given this box, which pixels belong to the
thing in it?". It reads the photo once, then traces every box in one go, and
says how sure it is of each shape.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

MODEL = "facebook/sam-vit-base"


class Tracer:
    def __init__(self, dev: torch.device):
        self.dev = dev
        self.processor = SamProcessor.from_pretrained(MODEL)
        self.model = SamModel.from_pretrained(MODEL).to(dev).eval()

    @torch.no_grad()
    def trace(self, photo: Image.Image, boxes: list[tuple[int, int, int, int]]) -> list[tuple[np.ndarray, float]]:
        """For each box: (strength, sureness).

        strength: one number per pixel of the photo, 0.0 (not the thing) to
        1.0 (the thing). sureness: SAM's own guess at how good the shape is,
        0.0 to 1.0.
        """
        if not boxes:
            return []
        inputs = self.processor(images=photo.convert("RGB"), input_boxes=[[list(map(float, box)) for box in boxes]], return_tensors="pt")
        original, reshaped = inputs.pop("original_sizes"), inputs.pop("reshaped_input_sizes")
        # The Mac's graphics chip cannot hold 64-bit decimals, so use 32-bit.
        inputs = {k: (v.float() if v.is_floating_point() else v).to(self.dev) for k, v in inputs.items()}
        outputs = self.model(**inputs, multimask_output=False)
        # binarize=False keeps the soft scores, which give a smooth edge.
        scores = self.processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), original, reshaped, binarize=False)[0]
        strength = scores[:, 0].float().sigmoid().numpy()
        sureness = outputs.iou_scores.flatten().cpu().tolist()
        return [(strength[n], float(sureness[n])) for n in range(len(boxes))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace the thing inside a box")
    parser.add_argument("photo", type=Path)
    parser.add_argument("box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    with Image.open(args.photo) as opened:
        photo = opened.convert("RGB")
    (strength, sureness), = Tracer(dev).trace(photo, [(args.box[0], args.box[1], args.box[2], args.box[3])])
    result = photo.convert("RGBA")
    result.putalpha(Image.fromarray((strength * 255).astype(np.uint8)))
    out = args.photo.with_name(args.photo.stem + "_traced.png")
    result.save(out)
    print(f"saved {out}  (sureness {sureness:.2f})")


if __name__ == "__main__":
    main()
