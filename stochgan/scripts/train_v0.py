"""Stage 2: CycleGAN sim-mask -> real-mask, SkyDreamer Appendix B settings.

A = sim (render -> rolling shutter -> fov blank), B = real (GateNet masks
reprojected to 64x64). G: A->B is the one that ends up in the SkyDreamer
pipeline; F: B->A exists only to close the cycle.

Objective is plain CycleGAN: LSGAN adversarial + L1 cycle with lambda 10,
Adam lr 1.5e-4 beta (0.5, 0.999), 50-deep replay buffer for the discriminators,
linear lr decay over the back half of training.

Both generators carry the per-pixel U[-1,1] noise channel. F needs it only for
architectural symmetry, but it also keeps the cycle from becoming a channel
where G could hide a deterministic code.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import models                      # noqa: E402


class ReplayBuffer:
    """Shrivastava et al. history of generated masks, as in the CycleGAN paper.

    Halves the chance that the discriminator chases the single newest batch,
    which on binary masks otherwise oscillates badly.
    """

    def __init__(self, size: int = 50):
        self.size, self.data = size, []

    def push_pop(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for el in x.detach():
            el = el.unsqueeze(0)
            if len(self.data) < self.size:
                self.data.append(el)
                out.append(el)
            elif random.random() > 0.5:
                i = random.randrange(self.size)
                out.append(self.data[i].clone())
                self.data[i] = el
            else:
                out.append(el)
        return torch.cat(out, 0)


def load_masks(path: str, device: str) -> torch.Tensor:
    m = np.load(path)["masks"].astype(np.float32)
    return torch.from_numpy(m).unsqueeze(1).to(device)      # (N,1,64,64) in {0,1}


def save_npz(path: str, *named: tuple[str, nn.Module]) -> None:
    """Flat npz of every parameter and buffer, prefixed by module name."""
    out = {}
    for name, mod in named:
        for k, v in mod.state_dict().items():
            out[f"{name}.{k}"] = v.detach().cpu().numpy()
    np.savez(path, **out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/sim/sim_masks.npz")
    ap.add_argument("--real", default="out/real/real_masks.npz")
    ap.add_argument("--out", default="runs/v0")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--decay-from", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lambda-cyc", type=float, default=10.0)
    # --- discriminator handicaps, all off by default so the defaults stay
    # --- exactly the SkyDreamer Appendix B recipe ---
    ap.add_argument("--d-lr", type=float, default=None,
                    help="separate lr for D (default: same as G)")
    ap.add_argument("--d-every", type=int, default=1,
                    help="update D once every N generator steps")
    ap.add_argument("--d-noise", type=float, default=0.0,
                    help="instance noise std on D inputs, annealed to 0 by --epochs")
    ap.add_argument("--label-smooth", type=float, default=1.0,
                    help="target for D on real samples (e.g. 0.9)")
    ap.add_argument("--ngf", type=int, default=32)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save-every", type=int, default=25)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device

    A = load_masks(a.sim, dev)
    B = load_masks(a.real, dev)
    print(f"sim {tuple(A.shape)}  real {tuple(B.shape)}  device {dev}")

    G = models.NoisyGenerator(ngf=a.ngf, n_blocks=a.blocks).to(dev)      # A -> B
    Fg = models.NoisyGenerator(ngf=a.ngf, n_blocks=a.blocks).to(dev)     # B -> A
    D_A = models.PatchDiscriminator(ndf=a.ndf).to(dev)
    D_B = models.PatchDiscriminator(ndf=a.ndf).to(dev)
    npar = lambda m: sum(p.numel() for p in m.parameters())
    print(f"G {npar(G)/1e6:.2f}M  F {npar(Fg)/1e6:.2f}M  "
          f"D_A {npar(D_A)/1e6:.2f}M  D_B {npar(D_B)/1e6:.2f}M")

    opt_g = torch.optim.Adam(itertools.chain(G.parameters(), Fg.parameters()),
                             lr=a.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()),
                             lr=a.d_lr if a.d_lr else a.lr, betas=(0.5, 0.999))

    def lr_lambda(ep):
        if ep < a.decay_from:
            return 1.0
        return max(0.0, 1.0 - (ep - a.decay_from) / max(1, a.epochs - a.decay_from))

    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda)

    mse, l1 = nn.MSELoss(), nn.L1Loss()
    pool_A, pool_B = ReplayBuffer(a.pool), ReplayBuffer(a.pool)
    n_iter = min(len(A), len(B)) // a.batch
    hist = []

    for ep in range(a.epochs):
        pa = torch.randperm(len(A), device=dev)
        pb = torch.randperm(len(B), device=dev)
        acc = np.zeros(5)
        t0 = time.time()
        sigma = a.d_noise * max(0.0, 1.0 - ep / a.epochs)   # annealed to 0
        loss_d_a = loss_d_b = torch.zeros((), device=dev)   # carried when D is skipped
        for it in range(n_iter):
            ra = models.to_pm1(A[pa[it * a.batch:(it + 1) * a.batch]])
            rb = models.to_pm1(B[pb[it * a.batch:(it + 1) * a.batch]])

            # ---- generators ----
            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            fake_b = G(ra)
            fake_a = Fg(rb)
            pb_, pa_ = D_B(fake_b), D_A(fake_a)
            loss_g_adv = (mse(pb_, torch.ones_like(pb_))
                          + mse(pa_, torch.ones_like(pa_)))
            # fresh noise on the way back: the cycle must survive any draw,
            # otherwise G learns to encode z in the output to help F.
            rec_a = Fg(fake_b)
            rec_b = G(fake_a)
            loss_cyc = l1(rec_a, ra) + l1(rec_b, rb)
            loss_g = loss_g_adv + a.lambda_cyc * loss_cyc
            loss_g.backward()
            opt_g.step()

            # ---- discriminators ----
            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad_(True)
            if it % a.d_every == 0:
                opt_d.zero_grad(set_to_none=True)
                fb = pool_B.push_pop(fake_b)
                fa = pool_A.push_pop(fake_a)
                if sigma > 0:      # instance noise: blurs the micro-texture cue
                    rb_, ra_ = rb + sigma * torch.randn_like(rb), ra + sigma * torch.randn_like(ra)
                    fb, fa = fb + sigma * torch.randn_like(fb), fa + sigma * torch.randn_like(fa)
                else:
                    rb_, ra_ = rb, ra
                pr_b, pf_b = D_B(rb_), D_B(fb)
                pr_a, pf_a = D_A(ra_), D_A(fa)
                loss_d_b = 0.5 * (mse(pr_b, torch.full_like(pr_b, a.label_smooth))
                                  + mse(pf_b, torch.zeros_like(pf_b)))
                loss_d_a = 0.5 * (mse(pr_a, torch.full_like(pr_a, a.label_smooth))
                                  + mse(pf_a, torch.zeros_like(pf_a)))
                (loss_d_a + loss_d_b).backward()
                opt_d.step()

            acc += [loss_g_adv.item(), loss_cyc.item(), loss_d_a.item(),
                    loss_d_b.item(), loss_g.item()]

        sch_g.step()
        sch_d.step()
        acc /= n_iter
        hist.append({"epoch": ep, "g_adv": acc[0], "cycle": acc[1],
                     "d_a": acc[2], "d_b": acc[3], "g_total": acc[4],
                     "lr": sch_g.get_last_lr()[0]})
        print(f"ep {ep:3d}/{a.epochs}  g_adv {acc[0]:.3f}  cyc {acc[1]:.4f}  "
              f"d_a {acc[2]:.3f}  d_b {acc[3]:.3f}  "
              f"lr {sch_g.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)

        if (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs:
            torch.save({"G": G.state_dict(), "F": Fg.state_dict(),
                        "D_A": D_A.state_dict(), "D_B": D_B.state_dict(),
                        "epoch": ep, "args": vars(a)},
                       os.path.join(a.out, "last.pt"))
            save_npz(os.path.join(a.out, "weights.npz"),
                     ("G", G), ("F", Fg), ("D_A", D_A), ("D_B", D_B))
            with open(os.path.join(a.out, "history.json"), "w") as f:
                json.dump(hist, f, indent=1)

    print(f"done -> {a.out}/last.pt, {a.out}/weights.npz")


if __name__ == "__main__":
    main()
