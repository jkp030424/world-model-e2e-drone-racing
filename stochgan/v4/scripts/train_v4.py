#!/usr/bin/env python
"""StochGAN v4: SkyDreamer Appendix B (v4/models_v4.py) + CycleGAN official defaults.

    python scripts_v3/train_v3.py --sim v4/data_matched/sim_masks.npz \
        --real v4/data_matched/real_masks.npz --out v4/runs/matched

Paper (App. B):  networks (stochgan/models_v3.py), Adam beta (0.5, 0.999), lr 1.5e-4.
CycleGAN official defaults (paper silent):
  LSGAN (MSE) adversarial, D loss x0.5, cycle L1 lambda 10, identity L1 0.5*lambda,
  image pool 50, lr constant for the first half then linear to 0, N(0,0.02) init.
Not in the paper, kept from v1: batch 16, 150 epochs (decay from 75).
No v2 sweep settings (no D handicap, no instance noise, no label smoothing).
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "v4"))
import models_v4 as M                        # noqa: E402
from scripts.train_v0 import ReplayBuffer, save_npz   # noqa: E402


def load(path, dev):
    m = np.load(path)["masks"].astype(np.float32)
    m = (m > 0).astype(np.float32)
    return torch.from_numpy(m).unsqueeze(1).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--decay-from", type=int, default=None, help="default epochs//2")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lambda-cyc", type=float, default=10.0)
    ap.add_argument("--lambda-idt", type=float, default=0.5)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--estimate", type=int, default=0, help="time N iterations, print ETA, exit")
    a = ap.parse_args()
    if a.decay_from is None:
        a.decay_from = a.epochs // 2
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device

    A, B = load(a.sim, dev), load(a.real, dev)
    G = M.init_normal(M.NoisyGenerator()).to(dev)        # sim -> real
    Fg = M.init_normal(M.NoisyGenerator()).to(dev)       # real -> sim
    D_A = M.init_normal(M.PatchDiscriminator()).to(dev)
    D_B = M.init_normal(M.PatchDiscriminator()).to(dev)
    print(f"sim {tuple(A.shape)} real {tuple(B.shape)} device {dev}", flush=True)

    opt_g = torch.optim.Adam(itertools.chain(G.parameters(), Fg.parameters()), lr=a.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()), lr=a.lr, betas=(0.5, 0.999))
    lam = lambda ep: 1.0 if ep < a.decay_from else max(0.0, 1.0 - (ep - a.decay_from + 1) / float(a.epochs - a.decay_from + 1))
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lam)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lam)
    mse, l1 = nn.MSELoss(), nn.L1Loss()
    pool_A, pool_B = ReplayBuffer(a.pool), ReplayBuffer(a.pool)
    n_iter = min(len(A), len(B)) // a.batch
    hist = []
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    print(f"G params {M.n_params(G):,}  D params {M.n_params(D_A):,}  iters/epoch {n_iter}", flush=True)
    t_est = None
    for ep in range(a.epochs):
        pa, pb = torch.randperm(len(A), device=dev), torch.randperm(len(B), device=dev)
        acc = np.zeros(6)
        t0 = time.time()
        for it in range(n_iter):
            ra = M.to_pm1(A[pa[it * a.batch:(it + 1) * a.batch]])
            rb = M.to_pm1(B[pb[it * a.batch:(it + 1) * a.batch]])
            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            idt_b, idt_a = G(rb), Fg(ra)
            loss_idt = (l1(idt_b, rb) + l1(idt_a, ra)) * a.lambda_cyc * a.lambda_idt
            fake_b, fake_a = G(ra), Fg(rb)
            pb_, pa_ = D_B(fake_b), D_A(fake_a)
            loss_adv = mse(pb_, torch.ones_like(pb_)) + mse(pa_, torch.ones_like(pa_))
            loss_cyc = (l1(Fg(fake_b), ra) + l1(G(fake_a), rb)) * a.lambda_cyc
            loss_g = loss_adv + loss_cyc + loss_idt
            loss_g.backward()
            opt_g.step()

            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            fb, fa = pool_B.push_pop(fake_b), pool_A.push_pop(fake_a)
            pr_b, pf_b = D_B(rb), D_B(fb)
            pr_a, pf_a = D_A(ra), D_A(fa)
            ld_b = 0.5 * (mse(pr_b, torch.ones_like(pr_b)) + mse(pf_b, torch.zeros_like(pf_b)))
            ld_a = 0.5 * (mse(pr_a, torch.ones_like(pr_a)) + mse(pf_a, torch.zeros_like(pf_a)))
            (ld_a + ld_b).backward()
            opt_d.step()
            if a.estimate and it == 9:
                torch.mps.synchronize() if dev == "mps" else None
                t_est = time.time()
            if a.estimate and it == 9 + a.estimate:
                torch.mps.synchronize() if dev == "mps" else None
                per = (time.time() - t_est) / a.estimate
                print(f"ESTIMATE {per*1000:.0f} ms/iter -> {per*n_iter:.0f} s/epoch -> "
                      f"{per*n_iter*a.epochs/3600:.2f} h for {a.epochs} epochs (+ checkpoints)", flush=True)
                return
            acc += [loss_adv.item(), loss_cyc.item() / a.lambda_cyc, loss_idt.item(),
                    ld_a.item(), ld_b.item(), loss_g.item()]
        lr_used = opt_g.param_groups[0]["lr"]
        sch_g.step()
        sch_d.step()
        acc /= n_iter
        hist.append({"epoch": ep, "g_adv": acc[0], "cycle_l1": acc[1], "idt": acc[2],
                     "d_a": acc[3], "d_b": acc[4], "g_total": acc[5], "lr": lr_used})
        print(f"ep {ep:3d}/{a.epochs} g_adv {acc[0]:.3f} cyc {acc[1]:.4f} idt {acc[2]:.4f} "
              f"d_a {acc[3]:.3f} d_b {acc[4]:.3f} lr {lr_used:.2e} {time.time() - t0:.0f}s", flush=True)
        if (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs:
            torch.save({"G": G.state_dict(), "F": Fg.state_dict(), "D_A": D_A.state_dict(),
                        "D_B": D_B.state_dict(), "epoch": ep, "args": vars(a), "arch": "models_v4"},
                       os.path.join(a.out, "last.pt"))
            if (ep + 1) % 50 == 0:
                torch.save({"G": G.state_dict(), "epoch": ep, "arch": "models_v4"},
                           os.path.join(a.out, f"G_ep{ep + 1}.pt"))
            save_npz(os.path.join(a.out, "weights.npz"), ("G", G), ("F", Fg), ("D_A", D_A), ("D_B", D_B))
            json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    print("done", a.out)


if __name__ == "__main__":
    main()
