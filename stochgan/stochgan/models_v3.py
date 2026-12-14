"""StochGAN v3 networks -- SkyDreamer Appendix B; CycleGAN official defaults where
the paper is silent. Flax-portable ops only.

Generator      c7s1-32, d64, d128, 6 x R128, u64, u32, c7s1-1-tanh, + 1 noise channel U[-1,1]
Discriminator  C32, C64, C128, C256, zero-pad, conv4-1        (PatchGAN)

Differences from the paper, and why:
  uk     nearest x2 + 3x3 reflect conv instead of a 3x3 stride-2 transposed conv.
         KEPT from v1/v2: transposed-conv padding differs between PyTorch and
         Flax and would shift the output on the port.
  IN     affine InstanceNorm (scale 1 / bias 0 at init == CycleGAN's
         non-affine IN at init). KEPT: maps 1:1 onto Flax GroupNorm(groups=C).
  c7s1-1-tanh  conv + tanh, no norm/ReLU (CycleGAN official; the paper's
         "same convention" cannot mean ReLU before tanh).
Changes from v1/v2 code (models.py), now matching the paper:
  dk     zero padding 1 (was reflect). The paper lists reflection padding only
         for c7s1, Rk and uk; CycleGAN's down-convs zero-pad.
  D      C32-C64-C128-C256 all stride 2, then ZeroPad(1) + conv4-1
         (was C64-C128-C256 s2, C512 s1, conv4-1 = CycleGAN n_layers=3, ndf=64).
         64x64 input -> 3x3 patch map.
  init   N(0, 0.02) conv weights, zero bias (CycleGAN init_type='normal').
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import binarize, to_01, to_pm1   # noqa: F401  (re-export)


def _norm(c):
    return nn.InstanceNorm2d(c, affine=True, track_running_stats=False, eps=1e-5)


class PadConv(nn.Module):
    def __init__(self, cin, cout, k, stride=1, pad=None, mode="reflect"):
        super().__init__()
        self.pad = (k // 2) if pad is None else pad
        self.mode = mode
        self.conv = nn.Conv2d(cin, cout, k, stride, 0, bias=True)

    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad,) * 4, mode=self.mode)
        return self.conv(x)


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.n1 = PadConv(c, c, 3), _norm(c)
        self.c2, self.n2 = PadConv(c, c, 3), _norm(c)

    def forward(self, x):
        return x + self.n2(self.c2(F.relu(self.n1(self.c1(x)))))


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv, self.norm = PadConv(cin, cout, 3), _norm(cout)

    def forward(self, x):
        return F.relu(self.norm(self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))))


class Generator(nn.Module):
    def __init__(self, in_ch=2, out_ch=1, ngf=32, n_blocks=6):
        super().__init__()
        self.c7s1_in, self.n_in = PadConv(in_ch, ngf, 7), _norm(ngf)
        self.d1, self.dn1 = PadConv(ngf, ngf * 2, 3, 2, 1, "constant"), _norm(ngf * 2)
        self.d2, self.dn2 = PadConv(ngf * 2, ngf * 4, 3, 2, 1, "constant"), _norm(ngf * 4)
        self.res = nn.Sequential(*[Residual(ngf * 4) for _ in range(n_blocks)])
        self.u1 = Up(ngf * 4, ngf * 2)
        self.u2 = Up(ngf * 2, ngf)
        self.c7s1_out = PadConv(ngf, out_ch, 7)

    def forward(self, x):
        h = F.relu(self.n_in(self.c7s1_in(x)))
        h = F.relu(self.dn1(self.d1(h)))
        h = F.relu(self.dn2(self.d2(h)))
        h = self.u2(self.u1(self.res(h)))
        return torch.tanh(self.c7s1_out(h))


class NoisyGenerator(nn.Module):
    def __init__(self, noise_ch=1, **kw):
        super().__init__()
        self.noise_ch = noise_ch
        self.net = Generator(in_ch=1 + noise_ch, **kw)

    def sample_noise(self, x, generator=None):
        return torch.rand(x.shape[0], self.noise_ch, *x.shape[2:], device=x.device,
                          dtype=x.dtype, generator=generator) * 2.0 - 1.0

    def forward(self, x, z=None):
        if z is None:
            z = self.sample_noise(x)
        return self.net(torch.cat([x, z], 1))


class PatchDiscriminator(nn.Module):
    """C32 (no IN), C64, C128, C256 -- 4x4 s2 p1, LeakyReLU 0.2 -- ZeroPad(1), conv4-1."""

    def __init__(self, in_ch=1, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c = [], in_ch
        for i, w in enumerate(widths):
            layers.append(nn.Conv2d(c, w, 4, 2, 1))
            if i:
                layers.append(_norm(w))
            layers.append(nn.LeakyReLU(0.2, True))
            c = w
        layers += [nn.ZeroPad2d(1), nn.Conv2d(c, 1, 4, 1, 0)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def init_normal(m: nn.Module, gain: float = 0.02) -> nn.Module:
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            nn.init.normal_(mod.weight, 0.0, gain)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.InstanceNorm2d) and mod.affine:
            nn.init.ones_(mod.weight)
            nn.init.zeros_(mod.bias)
    return m
