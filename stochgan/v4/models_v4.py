"""StochGAN v4 networks -- SkyDreamer Appendix B, CycleGAN official
(junyanz/pytorch-CycleGAN-and-pix2pix, ResnetGenerator / NLayerDiscriminator)
wherever the paper is silent.

Generator  (input_nc=2 = mask + 1 noise channel U[-1,1], output_nc=1, ngf=32, n_blocks=6)
  c7s1-32      ReflectionPad(3) Conv7 s1 -> IN -> ReLU
  d64, d128    Conv3 s2, zero pad 1      -> IN -> ReLU        (paper: no padding stated; CycleGAN zero)
  6 x R128     [ReflectionPad(1) Conv3 IN ReLU ReflectionPad(1) Conv3 IN] + skip   (no dropout)
  u64, u32     ConvTranspose3 s2 p1 output_padding 1 -> IN -> ReLU   (CycleGAN official)
  c7s1-1-tanh  ReflectionPad(3) Conv7 s1 -> tanh       (no IN / ReLU, CycleGAN official)
  IN = InstanceNorm2d(affine=False, track_running_stats=False)  (CycleGAN norm='instance')
  conv bias on (CycleGAN use_bias = True for InstanceNorm)

Discriminator  PatchGAN, ndf=32
  C32 (no IN), C64, C128, C256: Conv4 s2 p1 -> [IN] -> LeakyReLU 0.2   (ALL stride 2)
  ZeroPad(1) + Conv4 s1 -> 1 channel  (conv4-1)
  64x64 input -> 3x3 patch map.

Changes vs v3 (stochgan/models_v3.py):
  uk   nearest x2 + 3x3 conv  ->  ConvTranspose2d(3, s2, p1, op1)   (paper: "transposed Convolution")
  IN   affine=True            ->  affine=False                      (CycleGAN official default)
Init: N(0, 0.02) weights, zero bias (CycleGAN init_type='normal').
"""

from __future__ import annotations

import torch
import torch.nn as nn


def to_pm1(m):
    return m * 2.0 - 1.0


def binarize(y):
    return ((y + 1.0) * 0.5) > 0.5


def _norm(c):
    return nn.InstanceNorm2d(c, affine=False, track_running_stats=False, eps=1e-5)


class ResnetBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3, 1, 0, bias=True), _norm(c), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3, 1, 0, bias=True), _norm(c))

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, input_nc=2, output_nc=1, ngf=32, n_blocks=6):
        super().__init__()
        L = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, 7, 1, 0, bias=True), _norm(ngf), nn.ReLU(True)]
        for i in range(2):                                   # d64, d128
            m = 2 ** i
            L += [nn.Conv2d(ngf * m, ngf * m * 2, 3, 2, 1, bias=True), _norm(ngf * m * 2), nn.ReLU(True)]
        L += [ResnetBlock(ngf * 4) for _ in range(n_blocks)]
        for i in range(2):                                   # u64, u32
            m = 2 ** (2 - i)
            L += [nn.ConvTranspose2d(ngf * m, ngf * m // 2, 3, 2, 1, output_padding=1, bias=True),
                  _norm(ngf * m // 2), nn.ReLU(True)]
        L += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7, 1, 0, bias=True), nn.Tanh()]
        self.model = nn.Sequential(*L)

    def forward(self, x):
        return self.model(x)


class NoisyGenerator(nn.Module):
    """G(mask, z): concat [mask in [-1,1], z ~ U[-1,1]] -> Generator(input_nc=2)."""

    def __init__(self, noise_ch=1, **kw):
        super().__init__()
        self.noise_ch = noise_ch
        self.net = Generator(input_nc=1 + noise_ch, **kw)

    def sample_noise(self, x, generator=None):
        return torch.rand(x.shape[0], self.noise_ch, *x.shape[2:], device=x.device,
                          dtype=x.dtype, generator=generator) * 2.0 - 1.0

    def forward(self, x, z=None):
        if z is None:
            z = self.sample_noise(x)
        return self.net(torch.cat([x, z], 1))


class PatchDiscriminator(nn.Module):
    def __init__(self, input_nc=1, ndf=32, n_ck=4):
        super().__init__()
        L, c = [], input_nc
        for i in range(n_ck):                                # C32, C64, C128, C256
            w = ndf * 2 ** i
            L.append(nn.Conv2d(c, w, 4, 2, 1, bias=True))
            if i:
                L.append(_norm(w))
            L.append(nn.LeakyReLU(0.2, True))
            c = w
        L += [nn.ZeroPad2d(1), nn.Conv2d(c, 1, 4, 1, 0, bias=True)]   # conv4-1
        self.model = nn.Sequential(*L)

    def forward(self, x):
        return self.model(x)


def init_normal(m: nn.Module, gain: float = 0.02) -> nn.Module:
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(mod.weight, 0.0, gain)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    return m


def n_params(m):
    return sum(p.numel() for p in m.parameters())
