"""Stage 2, v2: train_v0.py plus the two terms the v1 post-mortem asked for.

Unchanged from v1: LSGAN + L1 cycle at lambda 10, Adam 1.5e-4 beta (0.5, 0.999),
50-deep replay buffers, linear lr decay over the tail, the noise channel on both
generators, and the discriminator handicaps (--d-every / --d-lr / --label-smooth
/ --d-noise) that v1 shipped but left off.

Added here:

  identity loss   lambda_id * (|G(b) - b| + |F(a) - a|). CycleGAN's own term,
                  dropped in SkyDreamer Appendix B. The cycle only says "a
                  round trip returns", which a generator can satisfy while
                  repainting the mask; identity says "a mask already in the
                  target domain comes out untouched". That is the direct
                  statement of what we want -- do not redraw the gate.

  TV penalty      lambda_tv * mean|grad G(a)|, anisotropic, on G's output only.
                  Aimed at one measured failure: 5.25 fake blobs per frame,
                  85% of them <=3 px (ANALYSIS_SMALL_BLOBS.md section 4). An
                  isolated speckle is almost pure perimeter, so TV charges it
                  far more per pixel than it charges the gate band.

                  NOT applied to F: TV's cheapest way to pay less is to draw
                  less, and v1 already draws the band too thin (5.46 px against
                  the real 3.50 -- wrong direction twice over). Keeping it off
                  F and small on G is deliberate; --lambda-tv is logged as its
                  own column so its share of the loss stays visible.

  resume          --resume <ckpt> continues from a saved state, optimizers and
                  replay buffers included, so the sweep's 20-epoch checkpoint
                  extends into the long run instead of restarting cold.

v1's shared scripts/train_v0.py is untouched; with --lambda-id 0 --lambda-tv 0
this file is the same objective.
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
    """Shrivastava et al. history of generated masks, as in the CycleGAN paper."""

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

    def state(self):
        return [t.cpu() for t in self.data]

    def load(self, data, device):
        self.data = [t.to(device) for t in data]


def load_masks(path: str, device: str) -> torch.Tensor:
    m = np.load(path)["masks"].astype(np.float32)
    return torch.from_numpy(m).unsqueeze(1).to(device)      # (N,1,64,64) in {0,1}


def total_variation(y: torch.Tensor) -> torch.Tensor:
    """Mean anisotropic TV of a (N,1,H,W) map in [-1,1].

    Mean, not sum, so the value does not depend on batch or resolution and
    --lambda-tv means the same thing if either changes.
    """
    dh = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs().mean()
    dw = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs().mean()
    return dh + dw


def save_npz(path: str, *named: tuple[str, nn.Module]) -> None:
    out = {}
    for name, mod in named:
        for k, v in mod.state_dict().items():
            out[f"{name}.{k}"] = v.detach().cpu().numpy()
    np.savez(path, **out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/v2/sim_t30/sim_masks.npz")
    ap.add_argument("--real", default="out/v2/real/real_masks.npz")
    ap.add_argument("--out", default="runs_v2/a")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--decay-from", type=int, default=20,
                    help="epoch to start linear lr decay (>= --epochs = no decay)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lambda-cyc", type=float, default=10.0)
    ap.add_argument("--lambda-id", type=float, default=0.0,
                    help="identity loss weight (CycleGAN uses 0.5 * lambda_cyc)")
    ap.add_argument("--lambda-tv", type=float, default=0.0,
                    help="total-variation penalty on G's output only")
    # --- discriminator handicaps ---
    ap.add_argument("--d-lr", type=float, default=None)
    ap.add_argument("--d-every", type=int, default=1)
    ap.add_argument("--d-noise", type=float, default=0.0)
    ap.add_argument("--label-smooth", type=float, default=1.0)
    ap.add_argument("--ngf", type=int, default=32)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--resume", default=None,
                    help="checkpoint to continue from (weights + optimizers)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device

    A = load_masks(a.sim, dev)
    B = load_masks(a.real, dev)
    print(f"sim {tuple(A.shape)}  real {tuple(B.shape)}  device {dev}")
    print(f"lambda cyc {a.lambda_cyc}  id {a.lambda_id}  tv {a.lambda_tv}")
    print(f"D: every {a.d_every} steps, lr {a.d_lr or a.lr}, "
          f"label smooth {a.label_smooth}, instance noise {a.d_noise}")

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
    pool_A, pool_B = ReplayBuffer(a.pool), ReplayBuffer(a.pool)
    hist = []
    ep0 = 0

    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        G.load_state_dict(ck["G"])
        Fg.load_state_dict(ck["F"])
        D_A.load_state_dict(ck["D_A"])
        D_B.load_state_dict(ck["D_B"])
        if "opt_g" in ck:
            opt_g.load_state_dict(ck["opt_g"])
            opt_d.load_state_dict(ck["opt_d"])
            # a cold Adam would re-estimate its moments over the first steps and
            # put a visible kink in the loss exactly where the runs are joined
            print("  optimizer state restored")
        else:
            print("  WARNING no optimizer state in the checkpoint (cold Adam)")
        if "pool_A" in ck:
            pool_A.load(ck["pool_A"], dev)
            pool_B.load(ck["pool_B"], dev)
        # lr is driven by this run's own schedule, so reset it to --lr: the
        # sweep ran flat (decay_from == epochs) and the long run decays its tail
        for g in opt_g.param_groups:
            g["lr"] = a.lr
        for g in opt_d.param_groups:
            g["lr"] = a.d_lr if a.d_lr else a.lr
        prev = ck.get("epoch", -1) + 1
        print(f"resumed {a.resume} (trained {prev} epochs) -> "
              f"{prev} + {a.epochs} = {prev + a.epochs} total")
        hp = os.path.join(os.path.dirname(a.resume), "history.json")
        if os.path.exists(hp):
            hist = json.load(open(hp))
            ep0 = prev

    def lr_lambda(ep):
        if ep < a.decay_from:
            return 1.0
        return max(0.0, 1.0 - (ep - a.decay_from) / max(1, a.epochs - a.decay_from))

    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda)

    mse, l1 = nn.MSELoss(), nn.L1Loss()
    n_iter = min(len(A), len(B)) // a.batch

    for ep in range(a.epochs):
        pa = torch.randperm(len(A), device=dev)
        pb = torch.randperm(len(B), device=dev)
        acc = np.zeros(7)
        t0 = time.time()
        sigma = a.d_noise * max(0.0, 1.0 - ep / a.epochs)   # annealed to 0
        loss_d_a = loss_d_b = torch.zeros((), device=dev)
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
            # fresh noise on the way back: the cycle must survive any draw
            rec_a = Fg(fake_b)
            rec_b = G(fake_a)
            loss_cyc = l1(rec_a, ra) + l1(rec_b, rb)
            loss_g = loss_g_adv + a.lambda_cyc * loss_cyc

            if a.lambda_id > 0:
                # G sees a real mask, F sees a sim mask: each is already in its
                # own output domain, so the identity map is the right answer
                loss_id = l1(G(rb), rb) + l1(Fg(ra), ra)
                loss_g = loss_g + a.lambda_id * loss_id
            else:
                loss_id = torch.zeros((), device=dev)

            if a.lambda_tv > 0:
                loss_tv = total_variation(fake_b)
                loss_g = loss_g + a.lambda_tv * loss_tv
            else:
                loss_tv = torch.zeros((), device=dev)

            loss_g.backward()
            opt_g.step()

            # ---- discriminators ----
            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad_(True)
            if it % a.d_every == 0:
                opt_d.zero_grad(set_to_none=True)
                fb = pool_B.push_pop(fake_b)
                fa = pool_A.push_pop(fake_a)
                if sigma > 0:
                    rb_ = rb + sigma * torch.randn_like(rb)
                    ra_ = ra + sigma * torch.randn_like(ra)
                    fb = fb + sigma * torch.randn_like(fb)
                    fa = fa + sigma * torch.randn_like(fa)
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
                    loss_d_b.item(), loss_g.item(), loss_id.item(),
                    loss_tv.item()]

        sch_g.step()
        sch_d.step()
        acc /= n_iter
        gep = ep0 + ep
        hist.append({"epoch": gep, "g_adv": acc[0], "cycle": acc[1],
                     "d_a": acc[2], "d_b": acc[3], "g_total": acc[4],
                     "identity": acc[5], "tv": acc[6],
                     "lr": sch_g.get_last_lr()[0]})
        extra = ""
        if a.lambda_id > 0:
            extra += f"  id {acc[5]:.4f}"
        if a.lambda_tv > 0:
            extra += f"  tv {acc[6]:.4f} (x{a.lambda_tv}={a.lambda_tv * acc[6]:.4f})"
        print(f"ep {gep:3d}  g_adv {acc[0]:.3f}  cyc {acc[1]:.4f}{extra}  "
              f"d_a {acc[2]:.3f}  d_b {acc[3]:.3f}  "
              f"lr {sch_g.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
              flush=True)

        if (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs:
            torch.save({"G": G.state_dict(), "F": Fg.state_dict(),
                        "D_A": D_A.state_dict(), "D_B": D_B.state_dict(),
                        "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                        "pool_A": pool_A.state(), "pool_B": pool_B.state(),
                        "epoch": gep, "args": vars(a)},
                       os.path.join(a.out, "last.pt"))
            save_npz(os.path.join(a.out, "weights.npz"),
                     ("G", G), ("F", Fg), ("D_A", D_A), ("D_B", D_B))
            with open(os.path.join(a.out, "history.json"), "w") as f:
                json.dump(hist, f, indent=1)

    print(f"done -> {a.out}/last.pt, {a.out}/weights.npz")


if __name__ == "__main__":
    main()
