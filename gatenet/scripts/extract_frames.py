#!/usr/bin/env python
"""Extract frames from a folder of videos, dropping near-duplicates.

Frames are written at the ORIGINAL resolution as PNG. No undistortion is ever
applied -- the network and the PnP both work in raw fisheye pixels, and
rectifying here would silently invalidate the camera model.

Usage:
  python scripts/extract_frames.py --videos data/raw_video --out data/frames \
      --every 5 --dedup phash --dedup-threshold 6
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg", ".webm")


def phash(img: np.ndarray, size: int = 8) -> np.ndarray:
    """64-bit perceptual hash via DCT of a 32x32 grayscale thumbnail."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size * 4, size * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:size, :size]
    flat = d.flatten()[1:]          # drop DC
    return flat > np.median(flat)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    ga = cv2.cvtColor(cv2.resize(a, (256, 192)), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, (256, 192)), cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(ga, gb))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder of source videos")
    ap.add_argument("--out", required=True, help="output folder (images/ + manifest.csv)")
    ap.add_argument("--every", type=int, default=5, help="keep 1 frame out of N")
    ap.add_argument("--max-per-clip", type=int, default=0, help="0 = unlimited")
    ap.add_argument("--dedup", choices=["none", "phash", "ssim"], default="phash")
    ap.add_argument("--dedup-threshold", type=float, default=6.0,
                    help="phash: max Hamming distance to call duplicate (0-63). "
                         "ssim: min similarity to call duplicate (0-1), try 0.97")
    ap.add_argument("--note", default="", help="free-text note stored in the manifest")
    args = ap.parse_args()

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    vids = sorted(f for f in os.listdir(args.videos) if f.lower().endswith(VIDEO_EXT))
    if not vids:
        print(f"no videos found in {args.videos}", file=sys.stderr)
        return 1

    rows = []
    total_read = total_kept = total_dup = 0
    for v in vids:
        clip_id = os.path.splitext(v)[0]
        cap = cv2.VideoCapture(os.path.join(args.videos, v))
        if not cap.isOpened():
            print(f"  !! cannot open {v}", file=sys.stderr)
            continue
        idx = kept = dup = 0
        ref_hash, ref_img = None, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % args.every == 0:
                is_dup = False
                if args.dedup == "phash":
                    h = phash(frame)
                    if ref_hash is not None and hamming(h, ref_hash) <= args.dedup_threshold:
                        is_dup = True
                    else:
                        ref_hash = h
                elif args.dedup == "ssim":
                    if ref_img is not None and ssim(frame, ref_img) >= args.dedup_threshold:
                        is_dup = True
                    else:
                        ref_img = frame.copy()
                if is_dup:
                    dup += 1
                else:
                    name = f"{clip_id}_{idx:06d}.png"
                    cv2.imwrite(os.path.join(img_dir, name), frame)
                    rows.append({"filename": name, "clip_id": clip_id,
                                 "frame_index": idx, "note": args.note})
                    kept += 1
                    if args.max_per_clip and kept >= args.max_per_clip:
                        break
            idx += 1
        cap.release()
        total_read += idx
        total_kept += kept
        total_dup += dup
        print(f"{v}: read {idx} frames -> kept {kept}, dropped {dup} near-duplicates")

    manifest = os.path.join(args.out, "manifest.csv")
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "clip_id", "frame_index", "note"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(vids)} clips, {total_read} frames read, {total_kept} kept, "
          f"{total_dup} duplicates dropped")
    print(f"images:   {img_dir}")
    print(f"manifest: {manifest}")
    print("\nNext: zip images/ and upload to CVAT, label per LABELING.md, "
          "export as 'CVAT for images 1.1'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
