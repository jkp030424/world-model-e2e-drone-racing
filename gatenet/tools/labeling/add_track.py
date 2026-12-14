"""Step 9a: pull ~200 EXTRA frames out of track's new train window.

    python tools/labeling/add_track.py --dry-run     # where they would land
    python tools/labeling/add_track.py               # frames + labels_add_v1.json

track is the only clip long enough (314 s) that the original 200-frame budget
left 1.57 s between samples -- about two full strides of the operator, so the
in-between frames are genuinely different pictures, not duplicates.

Where the new frames go: at the MIDPOINT between two existing samples. That
subdivides the existing grid instead of starting a new one, so the result stays
evenly spaced and no new frame lands next to an old one.

  tier 1   every midpoint inside the new train window          -> 148 slots
  tier 2   the 1/4 point of evenly chosen gaps, to reach the
           requested ~200. Deviation from "midpoint" noted in
           PRELABEL_V5.md; it is still a subdivision of the same grid.

Every candidate is phash-checked against BOTH bracketing originals and against
the previously accepted new frame, with the same Hamming threshold
sample_frames.py uses. Rejects are listed in data/excluded_add.csv so the
thinning is auditable.

Nothing is labelled here beyond the HSV pre-label: the frames then go through
filter_signs.py -> filter_objects.py -> exclude_frames.py, the same three
scripts and the same default thresholds as v2/v3/v4, so the extra frames cannot
be held to a different standard than the ones already in the set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C
from build_v5 import clip_window
from prelabel import label_frame

LABELS_ADD_V1 = os.path.join(C.ROOT, "data", "labels_add_v1.json")
DUPES_CSV = os.path.join(C.ROOT, "data", "review_v5", "add_rejected.csv")
PREFIX = "add_"


def plan(existing: list[int], lo_f: int, hi_f: int, target: int
         ) -> list[tuple[int, str]]:
    """Candidate frame indices: midpoints first, then quarter points."""
    inwin = [i for i in existing if lo_f <= i <= hi_f]
    gaps = [(inwin[k], inwin[k + 1]) for k in range(len(inwin) - 1)]
    out = [((a + b) // 2, "midpoint") for a, b in gaps]
    short = target - len(out)
    if short > 0 and gaps:
        # spread the extras evenly over the window rather than clumping them
        step = len(gaps) / short
        for j in range(short):
            a, b = gaps[min(len(gaps) - 1, int(j * step))]
            out.append((a + (b - a) // 4, "quarter"))
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="track")
    ap.add_argument("--target", type=int, default=200)
    ap.add_argument("--hamming-min", type=int, default=6,
                    help="same threshold sample_frames.py used")
    ap.add_argument("--png-level", type=int, default=3)
    ap.add_argument("--min-iou", type=float, default=0.98)
    ap.add_argument("--out", default=LABELS_ADD_V1)
    ap.add_argument("--rejects", default=DUPES_CSV)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    win = clip_window(args.clip)
    fps = win["fps"]
    lo_f, hi_f = int(round(win["lo"] * fps)), int(round(win["train_end"] * fps))
    existing = sorted(r["frame_index"] for r in C.read_index()
                      if r["clip"] == args.clip)
    cand = plan(existing, lo_f, hi_f, args.target)
    print(f"{args.clip}: train window {win['lo']:.1f}..{win['train_end']:.1f}s "
          f"= frames {lo_f}..{hi_f}")
    print(f"{len(existing)} existing samples, {sum(1 for i in existing if lo_f <= i <= hi_f)}"
          f" of them in the window -> {len(cand)} candidates "
          f"({sum(1 for _, k in cand if k == 'midpoint')} midpoint, "
          f"{sum(1 for _, k in cand if k == 'quarter')} quarter)")
    if args.dry_run:
        return

    # phash of the existing samples, so a candidate can be compared with the
    # two frames it sits between
    ex_hash: dict[int, np.ndarray] = {}
    for i in existing:
        if lo_f - 200 <= i <= hi_f + 200:
            img = cv2.imread(C.frame_path(args.clip, f"{args.clip}_{i:06d}.png"))
            if img is not None:
                ex_hash[i] = C.phash(img)

    path = os.path.join(C.RAW_DIR, f"{args.clip}.mp4")
    cap = cv2.VideoCapture(path)
    cfg = C.RedConfig.from_json(C.HSV_JSON)
    out_dir = os.path.join(C.FRAME_DIR, args.clip)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.rejects), exist_ok=True)

    want = {i: kind for i, kind in cand}
    records, rejects = [], []
    prev_new = None
    idx = 0
    while want:
        ok = cap.grab()
        if not ok:
            break
        if idx in want:
            kind = want.pop(idx)
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                h = C.phash(frame)
                near = [j for j in (max((e for e in existing if e <= idx),
                                        default=None),
                                    min((e for e in existing if e >= idx),
                                        default=None)) if j in ex_hash]
                d_ex = min((C.hamming(h, ex_hash[j]) for j in near), default=99)
                d_new = C.hamming(h, prev_new) if prev_new is not None else 99
                if min(d_ex, d_new) < args.hamming_min:
                    rejects.append({"frame_index": idx, "kind": kind,
                                    "time_s": round(idx / fps, 2),
                                    "hamming_to_existing": d_ex,
                                    "hamming_to_prev_new": d_new})
                else:
                    fn = f"{PREFIX}{args.clip}_{idx:06d}.png"
                    cv2.imwrite(os.path.join(out_dir, fn), frame,
                                [cv2.IMWRITE_PNG_COMPRESSION, args.png_level])
                    shapes, mask_area, iou, eps = label_frame(frame, cfg,
                                                              args.min_iou)
                    hh, ww = frame.shape[:2]
                    records.append({
                        "clip": args.clip, "filename": fn, "split": "train",
                        "frame_index": idx, "width": ww, "height": hh,
                        "mask_area": mask_area, "poly_iou": round(iou, 5),
                        "eps_px": eps, "red_detected": None,
                        "time_s": round(idx / fps, 4), "sampled_at": kind,
                        "shapes": [{"cls": s.cls, "parent": s.parent,
                                    "area": round(s.area, 1),
                                    "points": np.round(s.points, 1).tolist()}
                                   for s in shapes],
                        "dropped_shapes": 0, "dropped_area": 0,
                    })
                    prev_new = h
        idx += 1
    cap.release()

    with open(args.out, "w") as f:
        json.dump({"hsv": cfg.__dict__, "min_iou": args.min_iou,
                   "frames": records}, f)
    with open(args.rejects, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_index", "kind", "time_s",
                                          "hamming_to_existing",
                                          "hamming_to_prev_new"])
        w.writeheader()
        w.writerows(rejects)

    ious = np.array([r["poly_iou"] for r in records]) if records else np.zeros(1)
    withshape = sum(1 for r in records if r["shapes"])
    print(f"\nkept {len(records)}, rejected {len(rejects)} as near-duplicates")
    print(f"  with shapes {withshape}, NULL {len(records) - withshape}, "
          f"outer {sum(1 for r in records for s in r['shapes'] if s['cls'] == 'gate_outer')}, "
          f"inner {sum(1 for r in records for s in r['shapes'] if s['cls'] == 'gate_inner')}")
    print(f"  poly IoU min {ious.min():.4f} mean {ious.mean():.4f}")
    print(f"-> {args.out}\n-> {args.rejects}")


if __name__ == "__main__":
    main()
