#!/usr/bin/env python
"""Train GateNet on the real Roboflow export.

    python scripts/train_real.py --name real_v1 --epochs 1       # timing probe
    python scripts/train_real.py --name real_v1 --epochs 100     # the real run

Reuses models/gatenet.py (SkyDreamer-shaped U-Net, additive skips, 5 heads) and
gnet/losses.py unchanged. What is new is only the data path: gnet/coco_data.py
for the COCO -> rim-mask conversion and gnet/real_dataset.py for the
clip-balanced sampler and the augmentation.

Checkpoint selection uses IoU over LABELLED valid frames only. gnet.losses
.iou_dice scores an empty prediction on an empty target as 1.0, which is the
right thing for a loss curve but would let a model that predicts nothing
anywhere score 0.29 just from the 28 null frames. Both numbers are logged:
`val_iou_lab` drives `best.pt`, `val_iou_all` is the one to quote next to a
paper that does not separate them.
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

from gnet.coco_data import load_coco
from gnet.real_dataset import (AugCfg, ClipBalancedSampler, GateCocoDataset,
                               collate)
from gnet.losses import MultiScaleDiceBCE, iou_dice
from models.gatenet import build_model

LR_MILESTONES = (10, 33, 66, 90)
LR_GAMMA = math.sqrt(0.1)       # 1e-3 -> 3.2e-4 -> 1e-4 -> 3.2e-5 -> 1e-5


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


def run_train(model, loader, criterion, device, optimiser) -> tuple[float, float]:
    model.train(True)
    loss_sum = n = 0.0
    ious = []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x, return_logits=True)
        loss, _ = criterion(logits, y)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        loss_sum += float(loss.detach())
        n += 1
        iou, _ = iou_dice(torch.sigmoid(logits[-1].detach()), y)
        ious.append(iou.cpu())
    return loss_sum / max(1.0, n), float(torch.cat(ious).mean()) if ious else 0.0


@torch.no_grad()
def run_valid(model, loader, criterion, device) -> dict:
    model.train(False)
    loss_sum = n = 0.0
    ious, labelled = [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x, return_logits=True)
        loss, _ = criterion(logits, y)
        loss_sum += float(loss.detach())
        n += 1
        iou, _ = iou_dice(torch.sigmoid(logits[-1]), y)
        ious.append(iou.cpu())
        labelled.append((y.flatten(1).sum(1) > 0).cpu())
    if not ious:
        return {"loss": float("nan"), "iou_all": float("nan"),
                "iou_lab": float("nan"), "iou_null": float("nan")}
    iou = torch.cat(ious)
    lab = torch.cat(labelled)
    return {"loss": loss_sum / max(1.0, n),
            "iou_all": float(iou.mean()),
            "iou_lab": float(iou[lab].mean()) if lab.any() else float("nan"),
            "iou_null": float(iou[~lab].mean()) if (~lab).any() else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="data/roboflow_export_v1")
    ap.add_argument("--png-root", default="data/frames",
                    help="read <png-root>/<clip>/<orig>.png instead of the "
                         "re-encoded JPEG; '' to use the export images")
    ap.add_argument("--name", required=True, help="run name -> runs/<name>/")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--width-factor", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--bce-weight", type=float, default=2.0, help="Dice + w*BCE")
    ap.add_argument("--null-frac", type=float, default=0.15)
    ap.add_argument("--clip-power", type=float, default=1.0,
                    help="1 = flat across clips, 0 = natural frequency")
    ap.add_argument("--epoch-size", type=int, default=0, help="0 = n train frames")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--zoom-max", type=float, default=2.0)
    ap.add_argument("--rotate-deg", type=float, default=15.0)
    ap.add_argument("--max-hue", type=float, default=5.0,
                    help="OpenCV hue units (180 = full circle), so 5 == 10 real deg")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    seed_all(args.seed)
    device = pick_device(args.device)
    out_dir = os.path.join("runs", args.name)
    os.makedirs(out_dir, exist_ok=True)
    size = (args.width, args.height)

    tr_dir = os.path.join(args.export, "train")
    va_dir = os.path.join(args.export, "valid")
    tr_frames = load_coco(os.path.join(tr_dir, "_annotations.coco.json"))
    va_frames = load_coco(os.path.join(va_dir, "_annotations.coco.json"))

    aug = None if args.no_aug else AugCfg(zoom_max=args.zoom_max,
                                          rotate_deg=args.rotate_deg,
                                          max_hue=args.max_hue)
    png_root = args.png_root or None
    tr_ds = GateCocoDataset(tr_dir, tr_frames, size, aug, seed=args.seed,
                            png_root=png_root)
    va_ds = GateCocoDataset(va_dir, va_frames, size, None, seed=args.seed,
                            png_root=png_root)
    for tag, ds in (("train", tr_ds), ("valid", va_ds)):
        n_jpg = len(ds) - ds.n_png
        print(f"{tag} images: {ds.n_png} lossless PNG" +
              (f", {n_jpg} fell back to the export JPEG" if n_jpg else ""))
    sampler = ClipBalancedSampler(tr_frames, args.null_frac,
                                  args.epoch_size or len(tr_frames),
                                  args.clip_power, args.seed)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler,
                       num_workers=args.workers, collate_fn=collate,
                       drop_last=False, persistent_workers=args.workers > 0)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.workers, collate_fn=collate,
                       persistent_workers=args.workers > 0)

    model = build_model(width_factor=args.width_factor).to(device)
    criterion = MultiScaleDiceBCE(bce_weight=args.bce_weight, dice_weight=1.0)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimiser, milestones=list(LR_MILESTONES), gamma=LR_GAMMA)

    start_epoch, best = 1, -1.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        start_epoch = ck["epoch"] + 1
        best = ck.get("best", -1.0)
        for _ in range(ck["epoch"]):
            scheduler.step()
        print(f"resumed {args.resume} at epoch {start_epoch}")

    meta = {"args": vars(args), "device": str(device), "size": list(size),
            "channels": model.channels, "parameters": model.num_parameters(),
            "n_train": len(tr_frames), "n_valid": len(va_frames),
            "lr_milestones": list(LR_MILESTONES), "lr_gamma": LR_GAMMA,
            "aug": (aug.as_dict() if aug else None),
            "sampler": sampler.stats(),
            "images_png": {"train": tr_ds.n_png, "valid": va_ds.n_png}}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"device={device}  params={model.num_parameters():,}  "
          f"channels={model.channels}  input={size[0]}x{size[1]}")
    print(f"train {len(tr_frames)} frames, epoch = {len(sampler)} draws, "
          f"batch {args.batch_size} -> {math.ceil(len(sampler)/args.batch_size)} steps")
    print(f"valid {len(va_frames)} frames  "
          f"({sum(1 for f in va_frames if f.is_null)} null)")
    print(f"loss = Dice + {args.bce_weight}*BCE on all {model.n_outputs} heads")

    log_path = os.path.join(out_dir, "log.csv")
    if start_epoch == 1:
        with open(log_path, "w") as f:
            f.write("epoch,lr,train_loss,train_iou,val_loss,val_iou_all,"
                    "val_iou_lab,val_iou_null,seconds\n")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        sampler.set_epoch(epoch)
        tr_ds.set_epoch(epoch)
        lr_now = optimiser.param_groups[0]["lr"]
        tr_loss, tr_iou = run_train(model, tr_dl, criterion, device, optimiser)
        va = run_valid(model, va_dl, criterion, device)
        scheduler.step()
        dt = time.time() - t0

        print(f"ep {epoch:3d}/{args.epochs}  lr {lr_now:.2e}  "
              f"train {tr_loss:.4f} (IoU {tr_iou:.3f})  "
              f"val {va['loss']:.4f} (IoU all {va['iou_all']:.3f}, "
              f"lab {va['iou_lab']:.3f}, null {va['iou_null']:.3f})  {dt:.1f}s",
              flush=True)
        with open(log_path, "a") as f:
            f.write(f"{epoch},{lr_now:.6g},{tr_loss:.6f},{tr_iou:.6f},"
                    f"{va['loss']:.6f},{va['iou_all']:.6f},{va['iou_lab']:.6f},"
                    f"{va['iou_null']:.6f},{dt:.2f}\n")

        score = va["iou_lab"]
        ckpt = {"model": model.state_dict(), "epoch": epoch, "best": best,
                "width_factor": args.width_factor, "size": list(size),
                "val_iou_lab": score, "val_iou_all": va["iou_all"]}
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        if score == score and score > best:          # NaN-safe
            best = score
            ckpt["best"] = best
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))
            print(f"    new best val IoU (labelled) {best:.4f} -> best.pt", flush=True)

    print(f"\nbest val IoU (labelled) {best:.4f}")
    print(f"checkpoints: {out_dir}/best.pt, {out_dir}/last.pt\nlog: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
