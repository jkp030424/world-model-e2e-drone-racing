#!/usr/bin/env python
"""Train GateNet on a CVAT-labelled frame folder.

Usage:
  python scripts/train.py --data data/synth --name synth10 --epochs 10 --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.dataset import (AugmentConfig, GateMaskDataset, collate, load_annotations,
                          load_manifest, split_by_clip)
from gnet.losses import MultiScaleDiceBCE, iou_dice
from models.gatenet import build_model

LR_MILESTONES = (10, 33, 66, 90)
LR_GAMMA = math.sqrt(0.1)


def pick_device(name: str) -> torch.device:
    if name == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable, falling back to CPU", file=sys.stderr)
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable, falling back to CPU", file=sys.stderr)
        return torch.device("cpu")
    return torch.device(name)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimiser=None):
    train = optimiser is not None
    model.train(train)
    loss_sum = n_batches = 0
    ious, dices = [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x, return_logits=True)
            loss, _ = criterion(logits, y)
        if train:
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        loss_sum += float(loss.detach())
        n_batches += 1
        iou, dice = iou_dice(torch.sigmoid(logits[-1].detach()), y)
        ious.append(iou.cpu())
        dices.append(dice.cpu())
    return (loss_sum / max(1, n_batches),
            float(torch.cat(ious).mean()) if ious else 0.0,
            float(torch.cat(dices).mean()) if dices else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="folder with images/, annotations.xml, manifest.csv")
    ap.add_argument("--images", default=None, help="override <data>/images")
    ap.add_argument("--annotations", default=None, help="override <data>/annotations.xml")
    ap.add_argument("--manifest", default=None, help="override <data>/manifest.csv")
    ap.add_argument("--name", required=True, help="run name -> runs/<name>/")
    ap.add_argument("--width", type=int, default=360, help="input width (>= 360)")
    ap.add_argument("--height", type=int, default=240, help="input height (>= 240)")
    ap.add_argument("--width-factor", type=float, default=4.0,
                    help="divide every paper channel count by this")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--aug-strength", type=float, default=1.0, help="0 disables augmentation")
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.width < 360 or args.height < 240:
        print("refusing to train below 360x240: the 15 cm border would be sub-pixel "
              "at range (see REPORT.md)", file=sys.stderr)
        return 1

    images = args.images or os.path.join(args.data, "images")
    xml = args.annotations or os.path.join(args.data, "annotations.xml")
    manifest_path = args.manifest or os.path.join(args.data, "manifest.csv")

    seed_all(args.seed)
    device = pick_device(args.device)
    out_dir = os.path.join("runs", args.name)
    os.makedirs(out_dir, exist_ok=True)

    anns = load_annotations(xml)
    manifest = load_manifest(manifest_path)
    train_anns, val_anns = split_by_clip(anns, manifest, args.val_fraction, args.seed)
    if not train_anns:
        print("no training frames after the clip split", file=sys.stderr)
        return 1

    size = (args.width, args.height)
    aug = AugmentConfig(strength=args.aug_strength) if args.aug_strength > 0 else None
    train_ds = GateMaskDataset(images, train_anns, size, aug, manifest, seed=args.seed)
    val_ds = GateMaskDataset(images, val_anns, size, None, manifest, seed=args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=collate, drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate) if val_anns else None

    model = build_model(width_factor=args.width_factor).to(device)
    criterion = MultiScaleDiceBCE()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimiser, milestones=list(LR_MILESTONES), gamma=LR_GAMMA)

    train_clips = sorted({m for m in (manifest.get(a.name, "") for a in train_anns)})
    val_clips = sorted({m for m in (manifest.get(a.name, "") for a in val_anns)})
    meta = {"args": vars(args), "device": str(device),
            "channels": model.channels, "parameters": model.num_parameters(),
            "n_train": len(train_anns), "n_val": len(val_anns),
            "train_clips": train_clips, "val_clips": val_clips,
            "lr_milestones": list(LR_MILESTONES), "lr_gamma": LR_GAMMA}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"device={device}  params={model.num_parameters():,}  channels={model.channels}")
    print(f"train {len(train_anns)} frames / {len(train_clips)} clips, "
          f"val {len(val_anns)} frames / {len(val_clips)} clips")

    log_path = os.path.join(out_dir, "log.csv")
    with open(log_path, "w") as f:
        f.write("epoch,lr,train_loss,train_iou,val_loss,val_iou,val_dice,seconds\n")

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_now = optimiser.param_groups[0]["lr"]
        tr_loss, tr_iou, _ = run_epoch(model, train_dl, criterion, device, optimiser)
        if val_dl is not None:
            va_loss, va_iou, va_dice = run_epoch(model, val_dl, criterion, device)
        else:
            va_loss, va_iou, va_dice = float("nan"), float("nan"), float("nan")
        scheduler.step()
        dt = time.time() - t0
        print(f"ep {epoch:3d}/{args.epochs}  lr {lr_now:.2e}  "
              f"train {tr_loss:.4f} (IoU {tr_iou:.3f})  "
              f"val {va_loss:.4f} (IoU {va_iou:.3f}, Dice {va_dice:.3f})  {dt:.1f}s")
        with open(log_path, "a") as f:
            f.write(f"{epoch},{lr_now:.6g},{tr_loss:.6f},{tr_iou:.6f},"
                    f"{va_loss:.6f},{va_iou:.6f},{va_dice:.6f},{dt:.2f}\n")

        ckpt = {"model": model.state_dict(), "epoch": epoch,
                "width_factor": args.width_factor, "size": size,
                "val_iou": va_iou}
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        score = va_iou if val_dl is not None else tr_iou
        if score == score and score > best:   # NaN-safe
            best = score
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))

    print(f"\nbest val IoU {best:.4f}")
    print(f"checkpoints: {out_dir}/best.pt, {out_dir}/last.pt")
    print(f"log:         {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
