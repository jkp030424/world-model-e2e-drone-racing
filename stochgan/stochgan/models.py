"""StochGAN networks -- SkyDreamer Appendix B, restricted to Flax-portable ops.

Everything here is conv / instance-norm / relu / leaky-relu / tanh / nearest
upsample and nothing else. In particular the decoder upsamples with
`interpolate(nearest) + 3x3 conv` rather than ConvTranspose, because a
transposed conv is the one op whose padding convention differs between PyTorch
and Flax and would silently shift the output by a pixel on the port.

Generator  c7s1-32, d64, d128, 6 x R128, u64, u32, c7s1-1, tanh
Discriminator  PatchGAN, 4x4 stride-2 convs, InstanceNorm on every block but
the first, LeakyReLU(0.2).

The generator takes 2 input channels: the mask and one per-pixel noise channel
drawn from U[-1, 1]. Masks live in [-1, 1] (x = 2m - 1) so that the tanh output
and the input share a range and the identity map is representable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(c: int) -> nn.Module:
    # affine InstanceNorm == Flax GroupNorm(num_groups=c)
    return nn.InstanceNorm2d(c, affine=True, track_running_stats=False, eps=1e-5)


class ReflectConv(nn.Module):
    """Conv with explicit reflection padding (jnp.pad(mode='reflect') on the port)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, pad: int | None = None):
        super().__init__()
        self.pad = (k // 2) if pad is None else pad
        self.conv = nn.Conv2d(cin, cout, k, stride, 0, bias=True)

    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad,) * 4, mode="reflect")
        return self.conv(x)


class Residual(nn.Module):
    """Rk: conv-norm-relu, conv-norm, then add. No activation after the sum."""

    def __init__(self, c: int):
        super().__init__()
        self.c1, self.n1 = ReflectConv(c, c, 3), _norm(c)
        self.c2, self.n2 = ReflectConv(c, c, 3), _norm(c)

    def forward(self, x):
        h = F.relu(self.n1(self.c1(x)))
        return x + self.n2(self.c2(h))


class Up(nn.Module):
    """uk: nearest x2 then 3x3 stride-1 conv, standing in for ConvTranspose."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv, self.norm = ReflectConv(cin, cout, 3), _norm(cout)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return F.relu(self.norm(self.conv(x)))


class Generator(nn.Module):
    def __init__(self, in_ch: int = 2, out_ch: int = 1, ngf: int = 32,
                 n_blocks: int = 6):
        super().__init__()
        self.c7s1_in = ReflectConv(in_ch, ngf, 7)
        self.n_in = _norm(ngf)
        self.d1, self.dn1 = ReflectConv(ngf, ngf * 2, 3, 2), _norm(ngf * 2)
        self.d2, self.dn2 = ReflectConv(ngf * 2, ngf * 4, 3, 2), _norm(ngf * 4)
        self.res = nn.Sequential(*[Residual(ngf * 4) for _ in range(n_blocks)])
        self.u1 = Up(ngf * 4, ngf * 2)
        self.u2 = Up(ngf * 2, ngf)
        self.c7s1_out = ReflectConv(ngf, out_ch, 7)

    def forward(self, x):
        h = F.relu(self.n_in(self.c7s1_in(x)))
        h = F.relu(self.dn1(self.d1(h)))
        h = F.relu(self.dn2(self.d2(h)))
        h = self.res(h)
        h = self.u2(self.u1(h))
        return torch.tanh(self.c7s1_out(h))


class NoisyGenerator(nn.Module):
    """Generator wrapper that appends the U[-1, 1] per-pixel noise channel.

    Keeping the draw inside the module means every call site -- training, the
    diversity eval, the IoU eval -- gets noise the same way, and an explicit
    `z` can still be passed in when a fixed draw is needed.
    """

    def __init__(self, noise_ch: int = 1, **kw):
        super().__init__()
        self.noise_ch = noise_ch
        self.net = Generator(in_ch=1 + noise_ch, **kw)

    def sample_noise(self, x, generator=None):
        return torch.rand(x.shape[0], self.noise_ch, *x.shape[2:],
                          device=x.device, dtype=x.dtype,
                          generator=generator) * 2.0 - 1.0

    def forward(self, x, z=None):
        if z is None:
            z = self.sample_noise(x)
        return self.net(torch.cat([x, z], 1))


class PatchDiscriminator(nn.Module):
    """70x70-style PatchGAN; on 64x64 input the final map is 6x6."""

    def __init__(self, in_ch: int = 1, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        c = ndf
        for i in range(1, n_layers + 1):
            cout = min(ndf * 2 ** i, ndf * 8)
            stride = 2 if i < n_layers else 1
            layers += [nn.Conv2d(c, cout, 4, stride, 1), _norm(cout),
                       nn.LeakyReLU(0.2, True)]
            c = cout
        layers += [nn.Conv2d(c, 1, 4, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def to_pm1(m):
    """{0,1} mask -> [-1,1]."""
    return m * 2.0 - 1.0


def to_01(y):
    """[-1,1] generator output -> [0,1]."""
    return (y + 1.0) * 0.5


def binarize(y):
    """[-1,1] output -> {0,1} uint8 at the 0.5 threshold."""
    return (to_01(y) > 0.5)
