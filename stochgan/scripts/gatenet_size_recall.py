"""GateNet detection rate as a function of gate size.

Why this matters for StochGAN: the sim side is full of small distant gates and
the real side is not. Either the real footage genuinely contains fewer, or
GateNet stops seeing them below some size -- and those are very different
problems. This measures which.

Ground truth is the labelled band (gate_outer polygon minus its gate_inner
children), taken from the VALID split only; train frames are memorised and
would report a detection rate the field never sees.

Sizes are reported in 64x64 policy pixels, not sensor pixels, because that is
the unit the whole pipeline is judged in. The conversion is the same nominal
focal length the reprojection uses, so a "12 px gate" here is the same object
as a "12 px blob" in the dataset statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"
sys.path.insert(0, GATENET)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.coco_data import letterbox            # noqa: E402
from models.gatenet import build_model          # noqa: E402
from stochgan import reproject                  # noqa: E402

NET_WH = (384, 288)
EDGES = [0, 8, 12, 16, 24, 32, 48, 10 ** 9]


def band_masks(rec: dict) -> list[np.ndarray]:
    """One binary mask per labelled gate: outer polygon with its holes removed."""
    H, W = int(rec["height"]), int(rec["width"])
    shapes = rec.get("shapes") or []
    out = []
    for i, sh in enumerate(shapes):
        if sh.get("cls") != "gate_outer":
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.asarray(sh["points"], np.int32)], 1)
        for ch in shapes:
            if ch.get("cls") == "gate_inner" and ch.get("parent") == i:
                cv2.fillPoly(m, [np.asarray(ch["points"], np.int32)], 0)
        if m.any():
            out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(GATENET, "runs/real_v1/best.pt"))
    ap.add_argument("--labels", default=os.path.join(GATENET, "data/labels_v6.json"))
    ap.add_argument("--frames", default=os.path.join(GATENET, "data/frames"))
    ap.add_argument("--camera", default="configs/camera_v1.yaml")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--cover", type=float, default=0.5, help="recall counted as detected")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="out/report_v1/gatenet_size_recall.json")
    a = ap.parse_args()

    cfg = reproject.load_config(a.camera)
    # sensor px -> 64x64 px: the nominal focal length over the calibrated one
    scale = (float(cfg["nominal"]["focal_ratio"]) * int(cfg["nominal"]["size"])) \
        / float(cfg["real"]["fx"])

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = build_model(width_factor=ck.get("width_factor", 4.0)).to(a.device)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"GateNet {a.ckpt}: epoch {ck.get('epoch')}, "
          f"val_iou_lab {ck.get('val_iou_lab'):.4f}")
    print(f"sensor px -> 64x64 px scale: {scale:.5f} "
          f"(1 policy px = {1 / scale:.1f} sensor px)\n")

    frames = [f for f in json.load(open(a.labels))["frames"]
              if f["split"] == a.split]
    rows, missing = [], 0
    for rec in frames:
        # data/frames is laid out one directory per clip
        img = cv2.imread(os.path.join(a.frames, rec["clip"], rec["filename"]))
        if img is None:
            missing += 1
            continue
        gts = band_masks(rec)
        if not gts:
            continue
        lb = letterbox(img, NET_WH, pad_value=0)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(a.device)
        with torch.no_grad():
            prob = net.predict(x)[0, 0].float().cpu().numpy()
        pred = cv2.resize((prob > a.threshold).astype(np.uint8),
                          (int(rec["width"]), int(rec["height"])),
                          interpolation=cv2.INTER_NEAREST) > 0
        for g in gts:
            gb = g > 0
            ys, xs = np.where(gb)
            extent_px = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
            rows.append((extent_px * scale, float((gb & pred).sum() / gb.sum())))

    r = np.array(rows, float)
    print(f"{len(frames)} {a.split} frames, {len(r)} labelled gates"
          + (f" ({missing} images missing)" if missing else ""))
    print(f"\n{'size in 64x64 px':18s} {'n':>5s} {'detected':>9s} {'mean recall':>12s}")
    buckets = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        name = f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+"
        if len(s):
            print(f"{name:18s} {len(s):5d} {(s[:, 1] >= a.cover).mean():8.1%} "
                  f"{s[:, 1].mean():12.3f}")
        buckets.append({"size": name, "n": int(len(s)),
                        "detected": float((s[:, 1] >= a.cover).mean()) if len(s) else None,
                        "mean_recall": float(s[:, 1].mean()) if len(s) else None})
    print(f"{'overall':18s} {len(r):5d} {(r[:, 1] >= a.cover).mean():8.1%} "
          f"{r[:, 1].mean():12.3f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"split": a.split, "n_gates": int(len(r)), "scale": scale,
                   "cover": a.cover, "buckets": buckets}, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
