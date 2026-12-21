"""Make one set of D-FINE weights out of several: an average of saved passes, or a blend of two finders.

    python dfine_official_mix.py OUT.pth PART:SHARE:FILE.pth [PART:SHARE:FILE.pth ...]
    python dfine_official_mix.py OUT.pth --norms REPO SETTINGS.yml PHOTOS_FOLDER 1600 PART:SHARE:FILE.pth ...
    python dfine_official_mix.py --self-test

Every file saved by the official training code holds the finder twice:

    raw      the weights as the last training step left them
    smooth   a running average of the raw weights over recent steps (the official code's "ema");
             this is the copy the official code marks, and the one we export

PART says which of the two to take from a file, SHARE how much of it goes into the mix. The shares
must add up to 1. Examples:

    raw:1:pass14.pth                                    the raw weights of one pass, on their own
    raw:0.25:p11.pth raw:0.25:p12.pth raw:0.25:p13.pth raw:0.25:p14.pth    the average of four passes
    smooth:0.75:stock.pth smooth:0.25:pass14.pth        three quarters stock, one quarter taught

Why: to tell causes apart without training anything. If a finder taught at a constant step size is
worse only because its weights are never averaged over a long stretch (the stock finder's are
averaged over about 10,000 steps), the average of several passes should be better than each pass.
If the taught finder has truly moved somewhere worse, only a blend back towards stock should help.

--norms: some layers (batch norm) keep running measurements of what flows through them. After mixing
weights these measurements no longer belong to the mixed weights. With --norms they are measured
afresh by showing the mixed finder that many plain photos from the folder. No weight is trained.

The file written holds the mix as both raw and smooth, so every tool reads the same weights.
"""
import sys
from pathlib import Path

import torch


def part_of(saved: dict, part: str, path: str) -> dict:
    raw = saved.get("model")
    smooth = saved["ema"]["module"] if "ema" in saved else None
    chosen, other = (smooth, raw) if part == "smooth" else (raw, smooth)
    if chosen is None:
        if other is None:
            raise SystemExit(f"{path} holds neither 'model' nor 'ema'")
        print(f"NOTE: {path} has no {part} copy; its other copy is used")
        chosen = other
    return chosen


def mix(states: list[dict], shares: list[float]) -> dict:
    first = states[0]
    out = {}
    for key, value in first.items():
        for other in states[1:]:
            if key not in other or other[key].shape != value.shape:
                raise SystemExit(f"the files do not hold the same finder: '{key}' differs")
        if value.dtype.is_floating_point:
            out[key] = sum(share * state[key].double() for share, state in zip(shares, states)).to(value.dtype)
        else:
            out[key] = value.clone()  # counters: taken from the first file
    return out


def measure_norms(state: dict, repo: Path, settings: str, folder: Path, count: int) -> dict:
    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(repo))
    from src.core import YAMLConfig

    cfg = YAMLConfig(settings, resume=settings)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    model = cfg.model
    model.load_state_dict(state)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in norms:  # only these layers measure; everything else answers as it does in use
        m.reset_running_stats()
        m.momentum = None  # a plain average over all the batches shown
        m.train()
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    files = files[:: max(1, len(files) // count)][:count]
    with torch.no_grad():
        for start in range(0, len(files), 32):
            pixels = []
            for file in files[start : start + 32]:
                with Image.open(file) as opened:
                    pixels.append(np.asarray(opened.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)))
            model(torch.from_numpy(np.stack(pixels)).to(dev).permute(0, 3, 1, 2).float() / 255)
    for m in norms:
        m.eval()
    print(f"norm layers measured afresh: {len(norms)}, on {len(files)} plain photos")
    if not norms:
        raise SystemExit("no batch-norm layer was found in this finder: nothing was measured")
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        a = {"w": torch.tensor([1.0, 2.0]), "half": torch.tensor([1.0], dtype=torch.float16), "n": torch.tensor(7)}
        b = {"w": torch.tensor([3.0, 6.0]), "half": torch.tensor([3.0], dtype=torch.float16), "n": torch.tensor(9)}
        got = mix([a, b], [0.25, 0.75])
        assert torch.allclose(got["w"], torch.tensor([2.5, 5.0])) and got["half"].dtype == torch.float16 and float(got["half"]) == 2.5 and int(got["n"]) == 7
        assert torch.equal(mix([a], [1.0])["w"], a["w"])
        assert part_of({"model": a}, "smooth", "x") is a and part_of({"model": a, "ema": {"module": b}}, "smooth", "x") is b and part_of({"model": a, "ema": {"module": b}}, "raw", "x") is a
        try:
            mix([a, {"w": torch.zeros(3), "half": a["half"], "n": a["n"]}], [0.5, 0.5])
            raise AssertionError("a different shape was accepted")
        except SystemExit:
            pass
        print("self-test passed: shares applied, number types kept, counters from the first file, a different finder refused")
        return
    args = sys.argv[1:]
    out, args = args[0], args[1:]
    norms = None
    if args and args[0] == "--norms":
        norms, args = (Path(args[1]), args[2], Path(args[3]), int(args[4])), args[5:]
    specs = [spec.split(":", 2) for spec in args]
    if not specs or any(len(spec) != 3 or spec[0] not in ("raw", "smooth") for spec in specs):
        raise SystemExit("give every file as raw:SHARE:FILE or smooth:SHARE:FILE")
    shares = [float(share) for _, share, _ in specs]
    if abs(sum(shares) - 1) > 1e-6:
        raise SystemExit(f"the shares add up to {sum(shares)}, not 1")
    states = [part_of(torch.load(path, map_location="cpu", weights_only=False), part, path) for part, _, path in specs]
    state = mix(states, shares)
    if norms:
        state = measure_norms(state, *norms)
    torch.save({"model": state, "ema": {"module": state}}, out)
    print(f"written: {out} ({', '.join(f'{share:g} of the {part} copy of {Path(path).name}' for (part, _, path), share in zip(specs, shares))})")


if __name__ == "__main__":
    main()
