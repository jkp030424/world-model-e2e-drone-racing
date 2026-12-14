#!/usr/bin/env python
"""slides/predictions.png -- four valid frames, Original | GateNet output | Overlay.

Row choice rules, all of which matter for the slide to be honest:

  * valid split only, and only frames whose GT is certainly right. A frame is
    dropped if review_removed.csv says a sign_filter removal touched it:
    filter_signs.py deletes straight gate bars (a bar IS its own convex hull,
    so fill_ratio looks exactly like a sign slab), so those GTs may be missing
    a gate and the IoU would be scored against a wrong answer.
  * no recognisable people in frame.
  * the frame nearest that clip's MEDIAN IoU, not the clip's best frame --
    a slide of cherry-picked best cases says nothing about the model.

The middle panel is the raw binary decision (sigmoid > 0.5), white on black,
upscaled from the 384x288 the net actually predicts at. The letterbox padding
is 1 px wide here (1640x1232 is 1.3312, the net frame is 1.3333) so resizing
the mask straight back to full resolution is visually exact.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gnet.coco_data import load_coco                     # noqa: E402
from gnet.real_dataset import GateCocoDataset, collate   # noqa: E402
from models.gatenet import build_model                   # noqa: E402

EXPORT = os.path.join(ROOT, "data", "roboflow_export_v1")
PNG_ROOT = os.path.join(ROOT, "data", "frames")
OUT_DIR = os.path.join(ROOT, "slides")

MASK = (255, 235, 0)         # BGR cyan. The gates are red, so a red tint on a
                             # red gate is invisible; cyan is its opposite.
ALPHA = 0.45
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_DUPLEX

# clip -> (row caption, frame chosen near that clip's median IoU)
ROWS = [
    ("g23",   "Double gate",  "g23_008724.png"),
    ("g14",   "Close-up",     "g14_007240.png"),
    ("blur",  "Motion blur",  "blur_003845.png"),
    ("track", "Track run",    "track_024280.png"),
]
COLS = ["Original", "GateNet output", "Overlay"]


def frame_path(orig: str) -> str:
    clip = orig.split("_")[-2] if orig.count("_") >= 2 else orig
    for sub in ("", "g23", "g14", "blur", "track"):
        p = os.path.join(PNG_ROOT, sub, orig)
        if os.path.exists(p):
            return p
    for root, _, files in os.walk(PNG_ROOT):
        if orig in files:
            return os.path.join(root, orig)
    raise FileNotFoundError(orig)


def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    if mask.any():
        tint = np.zeros_like(img)
        tint[:] = MASK
        sel = mask.astype(bool)
        out[sel] = cv2.addWeighted(img, 1 - ALPHA, tint, ALPHA, 0)[sel]
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, MASK, 5)
    return out


def iou_of(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p > 0, g > 0
    u = np.logical_or(p, g).sum()
    return 1.0 if u == 0 else float(np.logical_and(p, g).sum()) / float(u)


@torch.no_grad()
def predict(names: list[str], device: torch.device, ckpt: str, size):
    ck = torch.load(ckpt, map_location="cpu")
    model = build_model(width_factor=ck.get("width_factor", 4.0)).to(device)
    model.load_state_dict(ck["model"])
    model.train(False)
    print(f"{ckpt}: epoch {ck.get('epoch')}, "
          f"val_iou_lab {ck.get('val_iou_lab', float('nan')):.4f}, "
          f"params {model.num_parameters():,}")

    d = os.path.join(EXPORT, "valid")
    frames = load_coco(os.path.join(d, "_annotations.coco.json"))
    ds = GateCocoDataset(d, frames, size, None, seed=0, png_root=PNG_ROOT)
    idx = {fr.orig: i for i, fr in enumerate(frames)}

    out = {}
    for n in names:
        x, y, _ = ds[idx[n]]
        prob = torch.sigmoid(model(x.unsqueeze(0).to(device),
                                   return_logits=True)[-1])
        p = (prob[0, 0].float().cpu().numpy() > 0.5).astype(np.uint8)
        g = (y[0].numpy() > 0.5).astype(np.uint8)
        out[n] = (p, g, iou_of(p, g))
    return out


def caption(width: int, height: int, text: str, scale: float,
            thick: int) -> np.ndarray:
    strip = np.full((height, width, 3), 255, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(strip, text, ((width - tw) // 2, (height + th) // 2),
                FONT, scale, BLACK, thick, cv2.LINE_AA)
    return strip


def side_label(height: int, width: int, title: str, iou: float) -> np.ndarray:
    """Right-hand strip: clip name over its IoU, big enough to read projected."""
    strip = np.full((height, width, 3), 255, np.uint8)
    lines = [(title, 1.5, 3, BLACK), (f"IoU {iou:.3f}", 2.0, 4, (40, 40, 40))]
    sizes = [cv2.getTextSize(t, FONT, s, k)[0] for t, s, k, _ in lines]
    total = sum(h for _, h in sizes) + 28
    y = (height - total) // 2
    for (t, s, k, col), (tw, th) in zip(lines, sizes):
        y += th
        cv2.putText(strip, t, (18, y), FONT, s, col, k, cv2.LINE_AA)
        y += 28
    return strip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "real_v1",
                                                   "best.pt"))
    ap.add_argument("--panel-w", type=int, default=560)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    device = torch.device(args.device)
    size = (384, 288)
    names = [n for _, _, n in ROWS]
    preds = predict(names, device, args.ckpt, size)

    gap, margin, cap_h = 16, 20, 74
    tiles_rows = []
    report = []
    for clip, title, name in ROWS:
        p, g, iou = preds[name]
        img = cv2.imread(frame_path(name))
        h, w = img.shape[:2]
        big = cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST)
        bw = np.dstack([big * 255] * 3)
        panels = [img, bw, overlay(img, big)]

        ph = int(round(args.panel_w * h / w))
        cells = []
        for i, pan in enumerate(panels):
            small = cv2.resize(pan, (args.panel_w, ph),
                               interpolation=cv2.INTER_AREA)
            cv2.rectangle(small, (0, 0), (args.panel_w - 1, ph - 1),
                          (205, 205, 205), 1)
            if i:
                cells.append(np.full((ph, gap, 3), 255, np.uint8))
            cells.append(small)
        band = np.hstack(cells)
        band = np.hstack([band,
                          np.full((ph, gap * 2, 3), 255, np.uint8),
                          side_label(ph, 300, title, iou)])
        tiles_rows.append(band)
        report.append({"clip": clip, "row": title, "frame": name,
                       "iou": round(iou, 4),
                       "pred_px": int(p.sum()), "gt_px": int(g.sum())})
        print(f"  {clip:6s} {name:22s} IoU {iou:.4f}  "
              f"pred {int(p.sum()):6d} px  gt {int(g.sum()):6d} px")

    width = max(b.shape[1] for b in tiles_rows)
    head = [caption(args.panel_w, cap_h, c, 1.6, 2) for c in COLS]
    hcells = []
    for i, hc in enumerate(head):
        if i:
            hcells.append(np.full((cap_h, gap, 3), 255, np.uint8))
        hcells.append(hc)
    header = np.hstack(hcells)
    header = np.hstack([header,
                        np.full((cap_h, width - header.shape[1], 3), 255,
                                np.uint8)])

    stack = [header]
    for b in tiles_rows:
        stack.append(np.full((gap, width, 3), 255, np.uint8))
        stack.append(b)
    sheet = np.vstack(stack)
    sheet = cv2.copyMakeBorder(sheet, margin, margin, margin, margin,
                               cv2.BORDER_CONSTANT, value=WHITE)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "predictions.png")
    cv2.imwrite(out, sheet)
    print(f"\nwrote {out}  {sheet.shape[1]}x{sheet.shape[0]}")

    sj = os.path.join(OUT_DIR, "sources.json")
    data = json.load(open(sj)) if os.path.exists(sj) else {}
    data["predictions"] = report
    json.dump(data, open(sj, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {sj}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
