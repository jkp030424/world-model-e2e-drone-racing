#!/usr/bin/env python
"""10 valid frames + ground truth for handoff_boseong_v2/samples.

    python scripts/make_bundle_samples.py

images/<name>.jpg        original 1640x1232 (JPEG q95)
gt_240x320/<name>.png    label on the GateNet input grid, {0,255}
gt_64/<name>.png         that label down the same 64x64 step, {0,255}
expected_64/<name>.png   the bundle's own output on images/<name>.jpg (torch, CPU)
                         -- a port is correct when it reproduces these
index.json               clip, IoU(expected_64, gt_64)
"""

from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "handoff_boseong_v2")
sys.path.insert(0, B)
from gatenet_rt import pipeline as P   # noqa: E402

PICK = {"blur": 2, "g14": 2, "g23": 2, "track": 3, "bg": 1}


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data/u320_v1/index.csv")))
            if r["split"] == "valid"]
    rng = np.random.default_rng(3)
    chosen = []
    for clip, k in PICK.items():
        pool = [r for r in rows if r["clip"] == clip and (int(r["is_null"]) == (clip == "bg"))]
        for j in rng.choice(len(pool), min(k, len(pool)), replace=False):
            chosen.append(pool[j])
    be = P.TorchBackend(os.path.join(B, "runs/u320/best.pt"), "cpu")
    und = P.Undistort(os.path.join(B, "configs/remap_320x240.npz"))
    out = os.path.join(B, "samples")
    for d in ("images", "gt_240x320", "gt_64", "expected_64"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    idx = []
    for r in chosen:
        stem = r["stem"]
        img = cv2.imread(os.path.join(ROOT, "data/frames", r["clip"], r["name"]))
        jp = os.path.join(out, "images", stem + ".jpg")
        cv2.imwrite(jp, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        gt = cv2.imread(os.path.join(ROOT, "data/u320_v1/valid/mask1x", stem + ".png"), 0) > 127
        cv2.imwrite(os.path.join(out, "gt_240x320", stem + ".png"), gt.astype(np.uint8) * 255)
        g64 = P.to64(gt.astype(np.uint8))
        cv2.imwrite(os.path.join(out, "gt_64", stem + ".png"), g64)
        m64, _, _ = P.frame_to_64(cv2.imread(jp), und, be)
        cv2.imwrite(os.path.join(out, "expected_64", stem + ".png"), m64)
        a, b = m64 > 0, g64 > 0
        u = (a | b).sum()
        idx.append({"file": stem, "clip": r["clip"], "gate": not bool(int(r["is_null"])),
                    "iou64_expected_vs_gt": float((a & b).sum() / u) if u else 1.0})
    json.dump(idx, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(json.dumps(idx, indent=1))


if __name__ == "__main__":
    main()
