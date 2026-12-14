#!/usr/bin/env python
"""Evaluate a GateNet checkpoint: IoU/Dice overall, per clip, per distance bin.

Distance bins need a ground-truth pose file, so they only appear for synthetic
data (`poses.json`). Also writes a few overlay images.

Usage:
  python scripts/eval.py --data data/synthetic --ckpt runs/synth10/best.pt --device mps
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.dataset import (GateMaskDataset, collate, load_annotations, load_manifest,
                          load_poses, split_by_clip)
from gnet.losses import iou_dice
from gnet.vis import grid, overlay
from models.gatenet import build_model

DIST_BINS = [(0.0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 1e9)]


def bin_label(lo: float, hi: float) -> str:
    return f"{lo:.1f}-{hi:.1f}m" if hi < 1e8 else f">{lo:.1f}m"


def frame_distance(pose: dict | None) -> float | None:
    """Nearest labelled gate for the frame; that is what the mask is dominated by."""
    if not pose:
        return None
    ds = [g["distance_m"] for g in pose.get("gates", {}).values()]
    return min(ds) if ds else None


def summarise(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": float("nan"), "median": float("nan")}
    a = np.asarray(values, dtype=np.float64)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0, help="must match the training seed")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--overlays", type=int, default=12, help="number of overlay images")
    ap.add_argument("--out", default=None, help="default <ckpt dir>/eval_<split>")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    size = tuple(ckpt.get("size", (360, 240)))
    model = build_model(width_factor=ckpt.get("width_factor", 4.0))
    model.load_state_dict(ckpt["model"])
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available())
                          else "cpu")
    model.to(device).eval()

    images = os.path.join(args.data, "images")
    anns = load_annotations(os.path.join(args.data, "annotations.xml"))
    manifest = load_manifest(os.path.join(args.data, "manifest.csv"))
    poses = load_poses(os.path.join(args.data, "poses.json"))
    train_anns, val_anns = split_by_clip(anns, manifest, args.val_fraction, args.seed)
    use = {"val": val_anns, "train": train_anns, "all": anns}[args.split]
    if not use:
        print(f"split '{args.split}' is empty", file=sys.stderr)
        return 1

    ds = GateMaskDataset(images, use, size, None, manifest, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    out_dir = args.out or os.path.join(os.path.dirname(args.ckpt), f"eval_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    per_frame = []
    overlay_imgs = []
    overlay_stride = max(1, len(use) // max(1, args.overlays))
    idx = 0
    with torch.no_grad():
        for x, y, metas in dl:
            prob = model.predict(x.to(device)).cpu()
            iou, dice = iou_dice(prob, y, args.threshold)
            for j, m in enumerate(metas):
                pose = poses.get(m["name"])
                per_frame.append({
                    "name": m["name"], "clip_id": m["clip_id"],
                    "iou": float(iou[j]), "dice": float(dice[j]),
                    "distance_m": frame_distance(pose),
                    "gt_positive_px": int((y[j, 0] > args.threshold).sum()),
                })
                if idx % overlay_stride == 0 and len(overlay_imgs) < args.overlays:
                    img = cv2.imread(os.path.join(images, m["name"]), cv2.IMREAD_COLOR)
                    img = cv2.resize(img, size)
                    vis = overlay(img, prob[j, 0].numpy(), y[j, 0].numpy(), args.threshold)
                    cv2.putText(vis, f"IoU {float(iou[j]):.2f}", (4, 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    overlay_imgs.append(vis)
                idx += 1

    ious = [f["iou"] for f in per_frame]
    dices = [f["dice"] for f in per_frame]
    with_gate = [f for f in per_frame if f["gt_positive_px"] > 0]

    report = {
        "ckpt": args.ckpt, "split": args.split, "size": list(size),
        "threshold": args.threshold, "n_frames": len(per_frame),
        "overall": {"iou": summarise(ious), "dice": summarise(dices)},
        "frames_with_gate": {"iou": summarise([f["iou"] for f in with_gate]),
                             "dice": summarise([f["dice"] for f in with_gate])},
        "per_clip": {}, "per_distance_bin": {},
    }

    print(f"{len(per_frame)} frames @ {size[0]}x{size[1]}  threshold {args.threshold}")
    print(f"overall            IoU {np.mean(ious):.4f}  Dice {np.mean(dices):.4f}")
    if with_gate:
        print(f"frames with a gate IoU {np.mean([f['iou'] for f in with_gate]):.4f}  "
              f"Dice {np.mean([f['dice'] for f in with_gate]):.4f}  "
              f"({len(with_gate)}/{len(per_frame)})")

    print("\nper clip")
    for clip in sorted({f["clip_id"] for f in per_frame}):
        rows = [f for f in per_frame if f["clip_id"] == clip]
        s_i, s_d = summarise([r["iou"] for r in rows]), summarise([r["dice"] for r in rows])
        report["per_clip"][clip] = {"iou": s_i, "dice": s_d}
        print(f"  {clip:<10} n={s_i['n']:<4} IoU {s_i['mean']:.4f}  Dice {s_d['mean']:.4f}")

    known = [f for f in per_frame if f["distance_m"] is not None]
    if known:
        print("\nper distance bin (nearest labelled gate; synthetic GT pose)")
        for lo, hi in DIST_BINS:
            rows = [f for f in known if lo <= f["distance_m"] < hi]
            s_i, s_d = summarise([r["iou"] for r in rows]), summarise([r["dice"] for r in rows])
            report["per_distance_bin"][bin_label(lo, hi)] = {"iou": s_i, "dice": s_d}
            if rows:
                print(f"  {bin_label(lo, hi):<10} n={s_i['n']:<4} "
                      f"IoU {s_i['mean']:.4f}  Dice {s_d['mean']:.4f}")
    else:
        print("\nno poses.json -> distance bins skipped (expected for real data)")

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, "per_frame.json"), "w") as f:
        json.dump(per_frame, f, indent=2)
    if overlay_imgs:
        cv2.imwrite(os.path.join(out_dir, "overlays.png"), grid(overlay_imgs, cols=4))
        for im, f in zip(overlay_imgs, per_frame[::overlay_stride]):
            cv2.imwrite(os.path.join(out_dir, f"overlay_{f['name']}"), im)

    print(f"\nwrote {out_dir}/metrics.json, per_frame.json, overlays.png")
    print("red = predicted mask, green = GT boundary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
