#!/usr/bin/env python
"""MPS speed check: G fwd+bwd (v3 vs v4), D, one full CycleGAN step (v4), matmul TFLOPS."""
import itertools, os, sys, time
import torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "v4"))
from stochgan import models_v3 as M3
import models_v4 as M
dev, S = "mps", torch.mps.synchronize

def bench(name, net, n=10):
    net = net.to(dev); x = torch.rand(16, 1, 64, 64, device=dev) * 2 - 1
    for _ in range(3): net(x).mean().backward()
    S(); t = time.time()
    for _ in range(n): net(x).mean().backward()
    S(); print(f"{name:12s} {(time.time() - t) / n * 1000:6.0f} ms fwd+bwd (batch 16)")

bench("v3 G", M3.NoisyGenerator()); bench("v4 G", M.NoisyGenerator()); bench("v4 D", M.PatchDiscriminator())
G, Fg, DA, DB = (M.init_normal(x).to(dev) for x in (M.NoisyGenerator(), M.NoisyGenerator(), M.PatchDiscriminator(), M.PatchDiscriminator()))
og = torch.optim.Adam(itertools.chain(G.parameters(), Fg.parameters()), 1.5e-4, betas=(0.5, 0.999))
od = torch.optim.Adam(itertools.chain(DA.parameters(), DB.parameters()), 1.5e-4, betas=(0.5, 0.999))
mse, l1 = nn.MSELoss(), nn.L1Loss()
ra = torch.rand(16, 1, 64, 64, device=dev) * 2 - 1; rb = ra.clone(); one = torch.ones(16, 1, 3, 3, device=dev)
for it in range(25):
    if it == 5: S(); t = time.time()
    og.zero_grad(); fb, fa = G(ra), Fg(rb)
    loss = (mse(DB(fb), one) + mse(DA(fa), one) + 10 * (l1(Fg(fb), ra) + l1(G(fa), rb))
            + 5 * (l1(G(rb), rb) + l1(Fg(ra), ra)))
    loss.backward(); og.step()
    od.zero_grad(); ld = mse(DB(rb), one) + mse(DB(fb.detach()), 0 * one) + mse(DA(ra), one) + mse(DA(fa.detach()), 0 * one)
    ld.backward(); od.step(); loss.item()
S(); per = (time.time() - t) / 20
n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 174
print(f"full step    {per * 1000:6.0f} ms/iter -> {per * n_iter:.0f} s/epoch ({n_iter} iter) -> {per * n_iter * 150 / 3600:.1f} h / 150 epochs")
x = torch.randn(4096, 4096, device=dev)
for _ in range(3): y = x @ x
S(); t = time.time()
for _ in range(20): y = x @ x
S(); print(f"matmul       {2 * 4096 ** 3 / ((time.time() - t) / 20) / 1e12:.2f} TFLOPS")
