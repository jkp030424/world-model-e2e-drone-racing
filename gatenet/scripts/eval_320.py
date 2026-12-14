#!/usr/bin/env python
"""Old (384x288 distorted, legacy arch) vs new (240x320 undistorted, appendix-A) GateNet.

    python scripts/eval_320.py --new runs/u320_scratch/best.pt --out runs/u320_scratch/eval

Common ground: the new 240x320 undistorted labels (data/u320_v1/valid, 15
restored blobs included). The old model's 288x384 probability map is cropped to
its letterbox content (383 px), resized to 320x240 (linear, on probability)
and pushed through the SAME undistort map, then thresholded at 0.5. The old
model's own-frame number (its 384x288 letterbox labels) is reported beside it.

Scenes (valid):
  all        every frame (empty pred on empty GT = IoU 1)
  labelled   frames with a gate
  double     labelled frames with >= 2 outer polygons (two gates in view)
  near       labelled frames in the top third by full-res GT area
  blur       clip blur          track   clip track
  g14 / g23  clips
False positives on gate-less valid frames: frames with ANY predicted pixel and
frames whose largest predicted component >= 139 px (200 px at 384x288 scaled
by area to 320x240; eval_real.py's headline threshold).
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

from gnet.camera320 import Camera320                       # noqa: E402
from gnet.coco_data import load_coco, letterbox_params      # noqa: E402
from gnet.real_dataset import GateCocoDataset               # noqa: E402
from gnet.u320_dataset import U320Dataset, load_index       # noqa: E402
from models.gatenet import build_model                      # noqa: E402

FP_PX = 139


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def maxcomp(m):
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    return int(st[1:, 4].max()) if n > 1 else 0


def to64(m):
    s = cv2.resize(m.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    return s >= 0.5


@torch.no_grad()
def predict(model, ds, device):
    out = []
    for i in range(len(ds)):
        x, y, meta = ds[i]
        p = torch.sigmoid(model(x[None].to(device), return_logits=True)[-1])[0, 0].cpu().numpy()
        out.append((p, y[0].numpy() > 0.5, meta))
    return out


def summarise(rows, key):
    out = {}
    def agg(sel):
        v = [r[key] for r in sel]
        return {"n": len(v), "mean": float(np.mean(v)) if v else None,
                "median": float(np.median(v)) if v else None,
                "min": float(np.min(v)) if v else None}
    lab = [r for r in rows if not r["is_null"]]
    cut = np.percentile([r["full_area"] for r in lab], 100 * 2 / 3)
    out["all"] = agg(rows)
    out["labelled"] = agg(lab)
    out["double"] = agg([r for r in lab if r["n_outer"] >= 2])
    out["near"] = agg([r for r in lab if r["full_area"] >= cut])
    for c in ("blur", "track", "g14", "g23"):
        out[c] = agg([r for r in lab if r["clip"] == c])
    nul = [r for r in rows if r["is_null"]]
    pk = key.replace("iou64", "pred").replace("iou", "pred")
    out["null_frames"] = len(nul)
    out["null_fp_any"] = sum(1 for r in nul if r[pk + "_area"] > 0)
    out[f"null_fp_comp>={FP_PX}px"] = sum(1 for r in nul if r[pk + "_maxcomp"] >= FP_PX)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/u320_v1")
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", default="runs/real_v1/best.pt")
    ap.add_argument("--export", default="data/roboflow_export_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu")
    cam = Camera320()
    mx, my = cam.maps(1)

    recs = load_index(a.data, "valid")
    ck = torch.load(a.new, map_location="cpu", weights_only=False)
    new = build_model(width_factor=ck.get("width_factor", 4.0)).eval().to(dev)
    new.load_state_dict(ck["model"])
    pn = predict(new, U320Dataset(a.data, recs, None), dev)

    ko = torch.load(a.old, map_location="cpu", weights_only=False)
    old = build_model(width_factor=ko.get("width_factor", 4.0), arch="v1").eval().to(dev)
    old.load_state_dict(ko["model"])
    va = {f.orig: f for f in load_coco(os.path.join(a.export, "valid", "_annotations.coco.json"))}
    frames = [va[r.name] for r in recs]
    po = predict(old, GateCocoDataset(os.path.join(a.export, "valid"), frames, (384, 288), None,
                                      png_root="data/frames"), dev)
    _, ox, oy, cw, chh = letterbox_params((1640, 1232), (384, 288))

    import csv
    idx = {r["name"]: r for r in csv.DictReader(open(os.path.join(a.data, "index.csv")))}
    rows = []
    for r, (pnew, gt, _), (pold, gt_old, _) in zip(recs, pn, po):
        bn = pnew >= 0.5
        content = pold[oy:oy + chh, ox:ox + cw]
        small = cv2.resize(content.astype(np.float32), (320, 240), interpolation=cv2.INTER_LINEAR)
        bo = cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) >= 0.5
        rows.append({"name": r.name, "clip": r.clip, "is_null": r.is_null, "n_outer": r.n_outer,
                     "full_area": int(idx[r.name]["full_area"]),
                     "iou_new": iou(bn, gt), "iou_old": iou(bo, gt),
                     "iou_old_native": iou(pold >= 0.5, gt_old),
                     "iou64_new": iou(to64(bn), to64(gt)), "iou64_old": iou(to64(bo), to64(gt)),
                     "pred_new_area": int(bn.sum()), "pred_new_maxcomp": maxcomp(bn),
                     "pred_old_area": int(bo.sum()), "pred_old_maxcomp": maxcomp(bo),
                     "pred_old_native_area": int((pold >= 0.5).sum()),
                     "pred_old_native_maxcomp": maxcomp(pold >= 0.5)})
    res = {"new_ckpt": a.new, "new_epoch": ck.get("epoch"), "old_ckpt": a.old,
           "new": summarise(rows, "iou_new"), "old_in_new_frame": summarise(rows, "iou_old"),
           "old_native_384x288": summarise(rows, "iou_old_native"),
           "new_64": summarise(rows, "iou64_new"), "old_64": summarise(rows, "iou64_old")}
    # null FP for old native uses 200 px at 384x288
    nul = [r for r in rows if r["is_null"]]
    res["old_native_384x288"]["null_fp_comp>=139px"] = None
    res["old_native_384x288"]["null_fp_comp>=200px@384"] = sum(
        1 for r in nul if r["pred_old_native_maxcomp"] >= 200)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ["all", "labelled", "double", "near", "blur", "track", "g14", "g23"]
    print(f"{'scene':10s} {'n':>4s} {'old(native)':>12s} {'old(new frame)':>15s} {'new':>8s}")
    for k in keys:
        n = res["new"][k]["n"]
        print(f"{k:10s} {n:4d} {res['old_native_384x288'][k]['mean']:12.4f} "
              f"{res['old_in_new_frame'][k]['mean']:15.4f} {res['new'][k]['mean']:8.4f}")
    for nm in ("old_in_new_frame", "new"):
        print(nm, "null", res[nm]["null_frames"], "fp_any", res[nm]["null_fp_any"],
              f"fp>={FP_PX}", res[nm][f"null_fp_comp>={FP_PX}px"])
    print("old native fp>=200@384", res["old_native_384x288"]["null_fp_comp>=200px@384"],
          "fp_any", res["old_native_384x288"]["null_fp_any"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
