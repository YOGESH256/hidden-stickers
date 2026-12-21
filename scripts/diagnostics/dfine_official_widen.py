"""Give the official D-FINE nano weights room for one more kind, keeping everything they have learned.

    python scripts/diagnostics/dfine_official_widen.py dfine_n_coco.pth dfine_n_coco_81.pth
    python scripts/diagnostics/dfine_official_widen.py --self-test

Why: the official training code can start from downloaded weights (train.py -t). When the new finder
has a different number of kinds, it loads only the layers whose shape still matches. The layers that
name the kinds change shape (80 rows to 81), so they would be left out and start again from nothing,
and the finder would have to relearn the names of all 80 kinds. Widened here first, every layer matches.

What is widened (the names are those in the official code, src/zoo/dfine/dfine_decoder.py):

    decoder.enc_score_head          one score per kind, when choosing where to look
    decoder.dec_score_head.0, 1, 2  one score per kind, for each round of the search
    decoder.denoising_class_embed   one row per kind and a last row meaning "nothing" (a training aid)

The 80 trained rows are copied. The new row starts out saying "almost surely not this kind" (0.01),
which is how the official code itself starts a fresh row.
"""
import math
import sys

import torch

OLD = 80
START = -math.log((1 - 0.01) / 0.01)  # the official code's bias_init_with_prob(0.01)


def widen(state: dict) -> tuple[dict, list[str]]:
    out, changed = {}, []
    for key, value in state.items():
        scores = key.startswith(("decoder.enc_score_head.", "decoder.dec_score_head."))
        if scores and value.shape[0] == OLD:
            new = torch.zeros((OLD + 1, *value.shape[1:]), dtype=value.dtype)
            new[:OLD] = value
            new[OLD] = START if key.endswith("bias") else 0.0
            out[key] = new
            changed.append(f"{key} {tuple(value.shape)} -> {tuple(new.shape)}")
        elif key == "decoder.denoising_class_embed.weight" and value.shape[0] == OLD + 1:
            new = torch.zeros((OLD + 2, value.shape[1]), dtype=value.dtype)
            new[:OLD], new[OLD], new[OLD + 1] = value[:OLD], value[:OLD].mean(0), value[OLD]  # the 80 kinds, the new kind, "nothing"
            out[key] = new
            changed.append(f"{key} {tuple(value.shape)} -> {tuple(new.shape)}")
        else:
            out[key] = value
    return out, changed


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        fake = {"backbone.stem.weight": torch.randn(4, 3), "decoder.enc_score_head.weight": torch.randn(80, 128), "decoder.enc_score_head.bias": torch.randn(80),
                "decoder.denoising_class_embed.weight": torch.randn(81, 128), "decoder.dec_bbox_head.0.layers.0.weight": torch.randn(128, 128)}
        for i in range(3):
            fake[f"decoder.dec_score_head.{i}.weight"], fake[f"decoder.dec_score_head.{i}.bias"] = torch.randn(80, 128), torch.randn(80)
        new, changed = widen(fake)
        assert len(changed) == 9, changed
        for key, value in fake.items():
            if key == "decoder.denoising_class_embed.weight":
                assert new[key].shape == (82, 128) and torch.equal(new[key][:80], value[:80]) and torch.equal(new[key][81], value[80])
            elif "score_head" in key:
                assert new[key].shape[0] == 81 and torch.equal(new[key][:80], value)
                assert float(new[key][80].abs().sum()) == 0.0 or (key.endswith("bias") and abs(float(new[key][80]) - START) < 1e-6)
            else:
                assert torch.equal(new[key], value)
        print(f"self-test passed: {len(changed)} layers widened, the 80 trained rows unchanged, everything else untouched")
        return
    source, target = sys.argv[1], sys.argv[2]
    saved = torch.load(source, map_location="cpu", weights_only=False)
    out = {}
    for part in ("model", "ema"):  # the official code tunes from the smoothed copy ("ema") when the file has one
        if part in saved:
            state = saved[part]["module"] if part == "ema" else saved[part]
            new, changed = widen(state)
            out[part] = {"module": new} if part == "ema" else new
            print(f"{part}: {len(changed)} layers widened")
            for line in changed:
                print(f"    {line}")
            if len(changed) != 9:
                raise SystemExit(f"expected 9 layers to widen in a nano file and found {len(changed)}: this is not the file this script was written for")
    if not out:
        raise SystemExit(f"{source} has neither 'model' nor 'ema' in it")
    torch.save(out, target)
    print(f"written: {target}")


if __name__ == "__main__":
    main()
