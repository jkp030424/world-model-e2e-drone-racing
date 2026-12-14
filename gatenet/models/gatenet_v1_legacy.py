"""GateNet: U-Net style gate-border segmentation net with 5 multi-scale outputs.

Structure follows the description of SkyDreamer appendix A / MonoRace GateNet:
  * encoder/decoder blocks are double (3x3 conv + BN + ReLU)
  * downsampling by 2x2 max pool
  * upsampling by 2x2 transposed conv + BN
  * skip connections are ELEMENTWISE ADDITION (not concatenation)
  * every decoder stage emits a 1x1 conv + sigmoid mask, giving 5 outputs at
    5 different resolutions
  * all channel counts are the base widths divided by a factor `f`

ASSUMPTIONS -- the paper tables were not available offline; see REPORT.md.
  1. Base widths are the standard U-Net ladder (64, 128, 256, 512, 1024),
     divided by `f` and floored to at least 1 channel.
  2. 5 outputs == one at the bottleneck (1/16 scale) plus one after each of the
     4 decoder stages (1/8, 1/4, 1/2, 1/1). A 4-stage decoder cannot otherwise
     produce 5 differently sized maps.
  3. Output head is a bare 1x1 conv to 1 channel, no intermediate activation.
  4. Transposed conv is 2x2 stride 2, followed by BN but NO ReLU before the
     additive skip (ReLU comes from the following double-conv block).
  5. BN affine, eps/momentum at torch defaults. No dropout.

This file is intentionally the only place the architecture is defined so it can
be swapped out wholesale.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_WIDTHS = (64, 128, 256, 512, 1024)


def _w(base: int, f: float) -> int:
    return max(1, int(round(base / f)))


class DoubleConv(nn.Module):
    """(3x3 conv -> BN -> ReLU) x 2."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    """2x2 transposed conv + BN, additive skip, then a double conv."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.conv = DoubleConv(cout, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.bn(self.up(x))
        x = _match_hw(x, skip)
        return self.conv(x + skip)


def _match_hw(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Pad/crop x to ref's spatial size.

    Needed because additive skips require exact shape agreement and the default
    360x240 input is not a multiple of 16 (360/16 = 22.5), so max-pool floors
    make the decoder come back one pixel short at some levels.
    """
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


class GateNet(nn.Module):
    """Returns 5 sigmoid masks, coarsest first: 1/16, 1/8, 1/4, 1/2, 1/1.

    `forward` returns logits when `return_logits=True` (used by the loss, which
    needs BCE-with-logits for numerical stability); the default returns
    probabilities so that the exported ONNX graph ends in a sigmoid.
    """

    n_outputs = 5

    def __init__(self, in_channels: int = 3, width_factor: float = 4.0,
                 out_channels: int = 1):
        super().__init__()
        self.width_factor = float(width_factor)
        c = [_w(b, width_factor) for b in BASE_WIDTHS]
        self.channels = c

        self.enc1 = DoubleConv(in_channels, c[0])
        self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2])
        self.enc4 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.pool = nn.MaxPool2d(2, 2, ceil_mode=False)

        self.up4 = Up(c[4], c[3])
        self.up3 = Up(c[3], c[2])
        self.up2 = Up(c[2], c[1])
        self.up1 = Up(c[1], c[0])

        self.head_b = nn.Conv2d(c[4], out_channels, 1)
        self.head4 = nn.Conv2d(c[3], out_channels, 1)
        self.head3 = nn.Conv2d(c[2], out_channels, 1)
        self.head2 = nn.Conv2d(c[1], out_channels, 1)
        self.head1 = nn.Conv2d(c[0], out_channels, 1)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> list[torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        logits = [self.head_b(b), self.head4(d4), self.head3(d3),
                  self.head2(d2), self.head1(d1)]
        if return_logits:
            return logits
        return [torch.sigmoid(z) for z in logits]

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Full-resolution probability map only, shape (N, 1, H, W)."""
        return self.forward(x)[-1]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(width_factor: float = 4.0, in_channels: int = 3) -> GateNet:
    return GateNet(in_channels=in_channels, width_factor=width_factor)
