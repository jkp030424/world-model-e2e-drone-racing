#!/usr/bin/env python
"""Train the appendix-A GateNet on the 320x240 undistorted flight-path data.

    python scripts/train_320.py --name u320_scratch --epochs 100

Same optimiser / LR schedule / loss / sampler / augmentation magnitudes as
runs/real_v1 (scripts/train_real.py): AdamW 1e-3 wd 1e-4, MultiStep x sqrt(0.1)
at 10/33/66/90, Dice + 2*BCE on all 5 heads (equal weights), batch 16,
100 epochs, null_frac 0.15, clip_power 0.5, zoom 2, rot 15, hue 5.
Only the data path differs (gnet/u320_dataset.py).

--init <ckpt> warm-starts from a checkpoint with the SAME architecture.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gnet.losses import MultiScaleDiceBCE                      # noqa: E402
from gnet.real_dataset import AugCfg, ClipBalancedSampler, collate  # noqa: E402
from gnet.u320_dataset import SIZE, U320Dataset, load_index    # noqa: E402
from models.gatenet import build_model                         # noqa: E402
from train_real import (LR_GAMMA, LR_MILESTONES, pick_device,  # noqa: E402
                        run_train, run_valid, seed_all)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/u320_v1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--width-factor", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--bce-weight", type=float, default=2.0)
    ap.add_argument("--null-frac", type=float, default=0.15)
    ap.add_argument("--clip-power", type=float, default=0.5)
    ap.add_argument("--zoom-max", type=float, default=2.0)
    ap.add_argument("--rotate-deg", type=float, default=15.0)
    ap.add_argument("--max-hue", type=float, default=5.0)
    ap.add_argument("--no-2x", action="store_true", help="augment from the 1x images")
    ap.add_argument("--init", default="", help="warm start (same architecture)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_all(args.seed)
    device = pick_device(args.device)
    out_dir = os.path.join(ROOT, "runs", args.name)
    os.makedirs(out_dir, exist_ok=True)

    tr, va = load_index(args.data, "train"), load_index(args.data, "valid")
    aug = AugCfg(zoom_max=args.zoom_max, rotate_deg=args.rotate_deg, max_hue=args.max_hue)
    tr_ds = U320Dataset(args.data, tr, aug, seed=args.seed, use_2x=not args.no_2x)
    va_ds = U320Dataset(args.data, va, None)
    sampler = ClipBalancedSampler(tr, args.null_frac, len(tr), args.clip_power, args.seed)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler,
                       num_workers=args.workers, collate_fn=collate,
                       persistent_workers=args.workers > 0)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.workers, collate_fn=collate,
                       persistent_workers=args.workers > 0)

    model = build_model(width_factor=args.width_factor).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device)
        model.load_state_dict(ck["model"])
        print(f"warm start from {args.init}")
    criterion = MultiScaleDiceBCE(bce_weight=args.bce_weight, dice_weight=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, list(LR_MILESTONES), LR_GAMMA)

    meta = {"args": vars(args), "size": list(SIZE), "arch": model.arch,
            "channels": model.channels, "parameters": model.num_parameters(),
            "n_train": len(tr), "n_valid": len(va), "aug": aug.as_dict(),
            "sampler": sampler.stats()}
    json.dump(meta, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    print(f"params {model.num_parameters():,} channels {model.channels} "
          f"train {len(tr)} valid {len(va)} device {device}", flush=True)

    log = os.path.join(out_dir, "log.csv")
    with open(log, "w") as f:
        f.write("epoch,lr,train_loss,train_iou,val_loss,val_iou_all,val_iou_lab,val_iou_null,seconds\n")
    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        sampler.set_epoch(ep)
        tr_ds.set_epoch(ep)
        lr = opt.param_groups[0]["lr"]
        tl, ti = run_train(model, tr_dl, criterion, device, opt)
        v = run_valid(model, va_dl, criterion, device)
        sched.step()
        dt = time.time() - t0
        print(f"ep {ep:3d} lr {lr:.1e} train {tl:.4f}/{ti:.3f} val {v['loss']:.4f} "
              f"IoU all {v['iou_all']:.4f} lab {v['iou_lab']:.4f} null {v['iou_null']:.3f} {dt:.0f}s",
              flush=True)
        with open(log, "a") as f:
            f.write(f"{ep},{lr:.6g},{tl:.6f},{ti:.6f},{v['loss']:.6f},{v['iou_all']:.6f},"
                    f"{v['iou_lab']:.6f},{v['iou_null']:.6f},{dt:.2f}\n")
        ck = {"model": model.state_dict(), "epoch": ep, "arch": model.arch,
              "width_factor": args.width_factor, "size": list(SIZE),
              "val_iou_lab": v["iou_lab"], "val_iou_all": v["iou_all"]}
        torch.save(ck, os.path.join(out_dir, "last.pt"))
        if v["iou_lab"] == v["iou_lab"] and v["iou_lab"] > best:
            best = v["iou_lab"]
            torch.save(ck, os.path.join(out_dir, "best.pt"))
    print(f"best val IoU (labelled) {best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
