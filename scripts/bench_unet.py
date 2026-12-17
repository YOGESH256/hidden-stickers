"""Time one training step of a small U-Net on this machine (random data).

Same shape as the two reference repos in the brief: 4 down/up levels,
widths 32-64-128-256-512, about 7.8M parameters, 3 output classes.
Prints seconds per step and the projected time for one pass over the
3,680 Oxford-IIIT Pet training images.
"""

import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 512), classes=3):
        super().__init__()
        self.downs = nn.ModuleList()
        cin = 3
        for w in widths:
            self.downs.append(block(cin, w))
            cin = w
        self.ups = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.ups.append(block(cin + w, w))
            cin = w
        self.head = nn.Conv2d(cin, classes, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x)
            if i < len(self.downs) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for u in self.ups:
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = u(torch.cat([x, s], 1))
        return self.head(x)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def bench(device, size, batch, steps, warmup=3):
    torch.manual_seed(0)
    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(batch, 3, size, size, device=device)
    y = torch.randint(0, 3, (batch, size, size), device=device)
    for i in range(warmup + steps):
        if i == warmup:
            sync(device)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    sync(device)
    per_step = (time.perf_counter() - t0) / steps
    epoch_min = per_step * (3680 / batch) / 60
    print(
        f"{device:>4}  {size}px  batch {batch:>2}  {per_step * 1000:7.0f} ms/step  "
        f"{batch / per_step:6.1f} img/s  one epoch ~{epoch_min:5.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    n = sum(p.numel() for p in UNet().parameters())
    print(f"torch {torch.__version__}  params {n / 1e6:.2f}M  mps {torch.backends.mps.is_available()}", flush=True)
    quick = "--quick" in sys.argv
    if torch.backends.mps.is_available():
        bench("mps", 128, 16, 10 if quick else 30)
        bench("mps", 128, 32, 10 if quick else 20)
        bench("mps", 256, 16, 5 if quick else 15)
    bench("cpu", 128, 16, 3 if quick else 8)
