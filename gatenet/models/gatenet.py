"""GateNet -- SkyDreamer appendix A, verbatim.

    Encoder            Decoder          Outputs
    inc-64/f      ->   up4-64/f    ->   outc4-1   (1/1)
    down1-128/f   ->   up3-64/f    ->   outc3-1   (1/2)
    down2-256/f   ->   up2-128/f   ->   outc2-1   (1/4)
    down3-512/f   ->   up1-256/f   ->   outc1-1   (1/8)
    down4-512/f                    ->   outc0-1   (1/16)

  * every block is a double (3x3 conv + BN + ReLU)
  * downk   = 2x2 max-pool, then a double conv with k output channels
  * upk     = transposed conv + BN, ADD the encoder skip, then a double conv
              with k output channels. The transposed conv therefore outputs the
              skip's channel count (the addition needs equal shapes).
  * outc-k  = 1x1 conv to one channel + sigmoid
  * Xavier-uniform init for every conv
  * orange gates: f = 4  ->  16, 32, 64, 128, 128 | 64, 32, 16, 16

Changes against the previous file (kept as models/gatenet_v1_legacy.py):
  down4 was 1024/f (256) -> now 512/f (128); decoder outputs were
  512/f,256/f,128/f,64/f -> now 256/f,128/f,64/f,64/f; Kaiming -> Xavier init.

Upsampling pads/crops to the skip's size (`_match_hw`), the same idea as the
reference PyTorch U-Net. 240x320 is a multiple of 16, so it is a no-op there.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ENC_BASE = (64, 128, 256, 512, 512)      # inc, down1..down4
DEC_BASE = (256, 128, 64, 64)            # up1..up4 (deepest first)


def _w(base: int, f: float) -> int:
    return max(1, int(round(base / f)))


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def _match_hw(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    dh, dw = ref.shape[-2] - x.shape[-2], ref.shape[-1] - x.shape[-1]
    if dh == 0 and dw == 0:
        return x
    if dh > 0 or dw > 0:
        x = F.pad(x, (max(dw, 0) // 2, max(dw, 0) - max(dw, 0) // 2,
                      max(dh, 0) // 2, max(dh, 0) - max(dh, 0) // 2))
    if dh < 0 or dw < 0:
        h, w = ref.shape[-2], ref.shape[-1]
        top, left = (x.shape[-2] - h) // 2, (x.shape[-1] - w) // 2
        x = x[..., top:top + h, left:left + w]
    return x


class Up(nn.Module):
    """transposed conv (cin -> c_skip) + BN, + skip, double conv -> cout."""

    def __init__(self, cin: int, c_skip: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, c_skip, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(c_skip)
        self.conv = DoubleConv(c_skip, cout)

    def forward(self, x, skip):
        x = _match_hw(self.bn(self.up(x)), skip)
        return self.conv(x + skip)


class GateNet(nn.Module):
    """Returns 5 maps, coarsest first: outc0 (1/16), outc1, outc2, outc3, outc4 (1/1)."""

    n_outputs = 5
    arch = "skydreamer_appA"

    def __init__(self, in_channels: int = 3, width_factor: float = 4.0,
                 out_channels: int = 1):
        super().__init__()
        f = float(width_factor)
        self.width_factor = f
        e = [_w(b, f) for b in ENC_BASE]
        d = [_w(b, f) for b in DEC_BASE]
        self.channels = {"enc": e, "dec": d}

        self.inc = DoubleConv(in_channels, e[0])
        self.down1 = DoubleConv(e[0], e[1])
        self.down2 = DoubleConv(e[1], e[2])
        self.down3 = DoubleConv(e[2], e[3])
        self.down4 = DoubleConv(e[3], e[4])
        self.pool = nn.MaxPool2d(2, 2)

        self.up1 = Up(e[4], e[3], d[0])
        self.up2 = Up(d[0], e[2], d[1])
        self.up3 = Up(d[1], e[1], d[2])
        self.up4 = Up(d[2], e[0], d[3])

        self.outc0 = nn.Conv2d(e[4], out_channels, 1)
        self.outc1 = nn.Conv2d(d[0], out_channels, 1)
        self.outc2 = nn.Conv2d(d[1], out_channels, 1)
        self.outc3 = nn.Conv2d(d[2], out_channels, 1)
        self.outc4 = nn.Conv2d(d[3], out_channels, 1)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_logits: bool = False):
        x1 = self.inc(x)
        x2 = self.down1(self.pool(x1))
        x3 = self.down2(self.pool(x2))
        x4 = self.down3(self.pool(x3))
        x5 = self.down4(self.pool(x4))
        u1 = self.up1(x5, x4)
        u2 = self.up2(u1, x3)
        u3 = self.up3(u2, x2)
        u4 = self.up4(u3, x1)
        logits = [self.outc0(x5), self.outc1(u1), self.outc2(u2),
                  self.outc3(u3), self.outc4(u4)]
        if return_logits:
            return logits
        return [torch.sigmoid(z) for z in logits]

    @torch.no_grad()
    def predict(self, x):
        return self.forward(x)[-1]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class GateNetFullRes(nn.Module):
    """Export wrapper: the highest-resolution LOGIT only."""

    def __init__(self, net: GateNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, return_logits=True)[-1]


def build_model(width_factor: float = 4.0, in_channels: int = 3, arch: str = "paper"):
    if arch in ("paper", "skydreamer_appA"):
        return GateNet(in_channels=in_channels, width_factor=width_factor)
    if arch in ("v1", "legacy"):
        from models.gatenet_v1_legacy import build_model as legacy
        return legacy(width_factor=width_factor, in_channels=in_channels)
    raise ValueError(arch)
