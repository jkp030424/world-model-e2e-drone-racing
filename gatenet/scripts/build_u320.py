#!/usr/bin/env python
"""Build the 320x240 undistorted training set (labels with the 60 restored blobs).

    python scripts/build_u320.py --out data/u320_v1

Per frame of data/roboflow_export_v1 (train + valid):

  label  = export polygons (outer - inner) at 1640x1232
         + the blobs of data/review_removed_verdict_v1.csv with verdict=gate
           (15 of the 60 review_removed.csv rows, 13 frames; the other 45 are red
           wall signs / booth panels or correct hand deletions -- checked by eye),
           i.e. the connected component of (HSV v1 auto label AND NOT final label)
           whose bbox matches the CSV row.

  valid/ : EXACT flight path, file-input variant
           img  = remap(INTER_AREA 320x240, linear)          240x320 BGR
           mask = remap(INTER_AREA 320x240 >= 0.5, nearest)   240x320 {0,255}
  train/ : the same at 2x (640x480 source, K scaled 2x) so zoom augmentation
           up to 2x crops real pixels instead of upsampling a 320x240 image.
           The 1x deploy-path pair is written too (img1x / mask1x).

Writes restore_log.csv with what was added per blob.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gnet.camera320 import Camera320                      # noqa: E402
from gnet.coco_data import load_coco, rasterise_full      # noqa: E402
import review_removed as RR                               # noqa: E402


def restore_masks(frames_by_name: dict, csv_path: str) -> tuple[dict, list]:
    rows = [r for r in csv.DictReader(open(csv_path)) if r.get("verdict", "gate") == "gate"]
    v1 = RR.load_stage(RR.CHAINS_V1)
    by_file: dict[str, list] = {}
    for r in rows:
        by_file.setdefault(r["filename"], []).append(r)
    add, log = {}, []
    for name, rs in by_file.items():
        fr = frames_by_name[name]
        h, w = fr.height, fr.width
        m1 = RR.fill(*v1[name], h, w)
        mf = rasterise_full(fr)
        removed = ((m1 == 1) & (mf == 0)).astype(np.uint8)
        nl, lab, stats, _ = cv2.connectedComponentsWithStats(removed, 8)
        extra = np.zeros((h, w), np.uint8)
        for r in rs:
            want = tuple(int(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
            hit = [k for k in range(1, nl)
                   if tuple(int(v) for v in stats[k][:4]) == want]
            if len(hit) != 1:
                raise RuntimeError(f"{name}: blob {want} matched {len(hit)} components")
            k = hit[0]
            if int(stats[k][4]) != int(r["area_px"]):
                raise RuntimeError(f"{name}: area {stats[k][4]} != csv {r['area_px']}")
            extra[lab == k] = 1
            log.append({"split": r["split"], "filename": name, "stage": r["stage"],
                        "bbox": "x{}_y{}_w{}_h{}".format(*want),
                        "area_px_full": int(r["area_px"])})
        add[name] = extra
    return add, log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/roboflow_export_v1")
    ap.add_argument("--png-root", default="data/frames")
    ap.add_argument("--removed-csv", default="data/review_removed_verdict_v1.csv",
                    help="rows with verdict=gate are restored (no verdict column = all rows)")
    ap.add_argument("--out", default="data/u320_v1")
    args = ap.parse_args()

    cam = Camera320()
    maps1, maps2 = cam.maps(1), cam.maps(2)
    frames = {}
    split_of = {}
    for sp in ("train", "valid"):
        for fr in load_coco(os.path.join(args.export, sp, "_annotations.coco.json")):
            frames[fr.orig] = fr
            split_of[fr.orig] = sp
    extra, log = restore_masks(frames, args.removed_csv)
    print(f"restoring {len(log)} blobs in {len(extra)} frames")

    index = []
    for name, fr in sorted(frames.items()):
        sp = split_of[name]
        p = os.path.join(args.png_root, fr.clip, fr.orig)
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            p = os.path.join(args.export, sp, fr.file_name)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img.shape[:2] != (fr.height, fr.width):
            raise ValueError(p)
        full = rasterise_full(fr)
        n_add = 0
        if name in extra:
            before = int(full.sum())
            full = np.maximum(full, extra[name])
            n_add = int(full.sum()) - before
        stem = os.path.splitext(name)[0]
        d = os.path.join(args.out, sp)
        for sub in ("img1x", "mask1x") + (("img2x", "mask2x") if sp == "train" else ()):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        im1 = cam.undistort_image(cam.downscale(img, 1), maps1)
        mk1 = cam.undistort_label(full, 1, maps1)
        cv2.imwrite(os.path.join(d, "img1x", stem + ".png"), im1)
        cv2.imwrite(os.path.join(d, "mask1x", stem + ".png"), mk1 * 255)
        if sp == "train":
            im2 = cam.undistort_image(cam.downscale(img, 2), maps2)
            mk2 = cam.undistort_label(full, 2, maps2)
            cv2.imwrite(os.path.join(d, "img2x", stem + ".png"), im2)
            cv2.imwrite(os.path.join(d, "mask2x", stem + ".png"), mk2 * 255)
        index.append({"split": sp, "name": name, "stem": stem, "clip": fr.clip,
                      "n_outer": len(fr.outer), "n_inner": len(fr.inner),
                      "is_null": int(full.sum() == 0),
                      "full_area": int(full.sum()), "restored_px_full": n_add,
                      "area_1x": int(mk1.sum())})
    with open(os.path.join(args.out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    with open(os.path.join(args.out, "restore_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"gatenet_K": cam.cfg, "source_K": cam.K_source.tolist(),
                   "dist": cam.dist.tolist(), "margins_1x": cam.margins(1),
                   "n": {sp: sum(1 for r in index if r["split"] == sp)
                         for sp in ("train", "valid")}}, f, indent=2)
    print({sp: sum(1 for r in index if r["split"] == sp) for sp in ("train", "valid")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
