#!/usr/bin/env python
"""Step 4 baseline: what GateNet itself does to a mask, on the v2 flight path.

    python scripts_v3/baseline_v3.py --out out/v3/baseline

ground truth  gatenet/data/u320_v1/valid/mask1x (export polygons + verified
              restored blobs, INTER_AREA 320x240, nearest remap) -> INTER_AREA
              64x64 -> 0.5. Same resampling as the prediction on purpose.
prediction    the original 1640x1232 PNG through handoff_boseong_v2's file path
              (INTER_AREA 320x240 -> remap -> GateNet -> 0.5 -> 64x64 -> 0.5)

Metrics (metrics_v2 definitions, blank = 0 rows):
  IoU (strict, per frame; labelled frames and all frames), 1-px tolerant IoU
  fake blobs per frame = predicted components touching no 1-px-dilated GT blob
  thickness ratio      = per GT blob, thickness of the prediction inside a 5x5
                         dilation of the blob / GT thickness (mean of ratios over
                         survivors, and ratio of means)
Also: blob thickness by extent bucket for GT64, GateNet64, sim v4 and real v3,
to check that the renderer's band thickness matches at equal apparent size.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))
GATENET = os.path.abspath(os.path.join(ROOT, "..", "gatenet"))
BUNDLE = os.path.join(GATENET, "handoff_boseong_v2")
sys.path.insert(0, BUNDLE)

import metrics_v2 as MV                                   # noqa: E402
from baseline_gatenet import paired_blob_rows             # noqa: E402
from gatenet_rt import pipeline as P                      # noqa: E402


def blob_table(masks):
    return MV.thickness_by_bucket(MV.blob_rows(masks, 64, 0))


def load_png_dir(d):
    fs = sorted(glob.glob(os.path.join(d, "*.png")))
    return (np.stack([cv2.imread(f, 0) for f in fs]) > 127).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(GATENET, "data/u320_v1"))
    ap.add_argument("--frames", default=os.path.join(GATENET, "data/frames"))
    ap.add_argument("--ckpt", default=os.path.join(BUNDLE, "runs/u320/best.pt"))
    ap.add_argument("--sim", default="data/sim_v4/stochgan_rendered_v1/rendered")
    ap.add_argument("--real", default="out/v3/real/real_masks.npz")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    be = P.TorchBackend(a.ckpt, a.device)
    und = P.Undistort(os.path.join(BUNDLE, "configs/remap_320x240.npz"))
    rows = [r for r in csv.DictReader(open(os.path.join(a.data, "index.csv"))) if r["split"] == "valid"]
    gt, pr, lab = [], [], []
    for r in rows:
        m = cv2.imread(os.path.join(a.data, "valid/mask1x", r["stem"] + ".png"), 0) > 127
        gt.append(P.to64(m.astype(np.uint8)) > 0)
        fr = cv2.imread(os.path.join(a.frames, r["clip"], r["name"]))
        m64, _, _ = P.frame_to_64(fr, und, be)
        pr.append(m64 > 0)
        lab.append(not bool(int(r["is_null"])))
    gt, pr, lab = np.stack(gt).astype(np.uint8), np.stack(pr).astype(np.uint8), np.array(lab)
    gt_ne = gt.reshape(len(gt), -1).any(1)

    iou = MV.iou(gt, pr)
    prs = paired_blob_rows(gt, pr, 64, 0)
    fake = MV.fake_blobs(gt, pr, 64, 0)
    res = {"n_valid": int(len(gt)), "n_labelled": int(lab.sum()),
           "n_gt64_nonempty": int(gt_ne.sum()),
           "iou_all": float(iou.mean()),
           "iou_labelled": float(iou[lab].mean()),
           "iou_gt64_nonempty": float(iou[gt_ne].mean()),
           "tolerant_1px_labelled": MV.tolerant(gt[lab], pr[lab], 1),
           "fake_blobs": fake,
           "fake_blobs_per_frame_labelled": MV.fake_blobs(gt[lab], pr[lab], 64, 0)["per_frame_mean"],
           "thickness_change": MV.pooled_thickness_change(prs),
           "thickness_change_by_bucket": MV.thickness_change_table(
               prs, cats=["A_far", "B_clipped"]),
           "blob_survival": float(np.mean([r["substantial"] for r in prs])) if prs else None,
           "gt64_shape": MV.frame_shape_stats(gt[lab]),
           "pred64_shape": MV.frame_shape_stats(pr[lab])}
    sim = load_png_dir(a.sim)
    tables = {"gt64_valid": blob_table(gt[lab]), "gatenet64_valid": blob_table(pr[lab]),
              "sim_v4": blob_table(sim)}
    if os.path.exists(a.real):
        tables["real_v3"] = blob_table((np.load(a.real)["masks"] > 0).astype(np.uint8))
    # thickness for blobs that do NOT touch the border (whole gates) -- the
    # clipped fragments differ by composition, not by rendering
    def inner_rows(masks):
        r = MV.blob_rows(masks, 64, 0)
        return r[r[:, 3] == 0] if len(r) else r
    tables_inner = {"gt64_valid": MV.thickness_by_bucket(inner_rows(gt[lab])),
                    "gatenet64_valid": MV.thickness_by_bucket(inner_rows(pr[lab])),
                    "sim_v4": MV.thickness_by_bucket(inner_rows(sim))}
    if os.path.exists(a.real):
        tables_inner["real_v3"] = MV.thickness_by_bucket(
            inner_rows((np.load(a.real)["masks"] > 0).astype(np.uint8)))
    res["thickness_by_bucket_all_blobs"] = tables
    res["thickness_by_bucket_not_touching_edge"] = tables_inner
    json.dump(res, open(os.path.join(a.out, "baseline.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "valid64.npz"), gt=gt, pred=pr, labelled=lab)
    print(json.dumps({k: res[k] for k in ("n_valid", "n_labelled", "iou_all", "iou_labelled",
                                          "iou_gt64_nonempty", "fake_blobs_per_frame_labelled",
                                          "thickness_change", "blob_survival")}, indent=1))
    for name, t in (("ALL blobs", tables), ("blobs NOT on edge", tables_inner)):
        print(f"\nthickness by extent bucket ({name}): n / thickness / thickness:extent")
        for b in MV.SIZE_NAMES:
            print(f"  {b:6s} " + "  ".join(
                f"{k}: {t[k][b]['n']:4d} {t[k][b].get('thickness', float('nan')):.2f} "
                f"{t[k][b].get('thickness_ratio', float('nan')):.3f}" for k in t))
    print("fake blobs:", json.dumps(fake))


if __name__ == "__main__":
    main()
