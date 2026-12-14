"""Step 4: turn every sampled frame into gate_outer / gate_inner polygons.

    python tools/labeling/prelabel.py

Output: data/labels.json  (one record per frame, polygons in image pixels)

Design notes the spec asks for:
  * polygons are NOT forced to 4 points -- the wide-angle lens visibly bends the
    gate bars, so a quad would cut the corners off. approxPolyDP runs with a
    small ABSOLUTE tolerance and keeps as many vertices as the curve needs.
  * every frame is checked by repainting the polygons into a mask and comparing
    with the mask they came from. If that IoU is under --min-iou the tolerance
    is tightened and the frame is retried; the final value is stored so a bad
    frame can be found later.
  * one merged outer with two holes (the G2/G3 double gate) is left alone.
  * the bg clip is labelled too, but only so that red detections there get
    flagged; its shapes are dropped and it ships as null images.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C

LABELS_JSON = os.path.join(C.ROOT, "data", "labels.json")
EPS_LADDER = (1.5, 1.0, 0.6, 0.3)


def label_frame(img: np.ndarray, cfg: C.RedConfig, min_iou: float
                ) -> tuple[list[C.Shape], int, float, float]:
    """Return (shapes, mask_area, poly_iou, eps_used)."""
    mask = C.red_mask(img, cfg)
    h, w = mask.shape
    ref = _reference(mask, cfg, h, w)
    best = ([], 0.0, EPS_LADDER[0])
    for eps in EPS_LADDER:
        shapes = C.extract_shapes(mask, cfg, eps_px=eps)
        iou = C.mask_iou(C.rasterise(shapes, h, w), ref)
        if iou > best[1]:
            best = (shapes, iou, eps)
        if iou >= min_iou:
            break
    shapes, iou, eps = best
    return shapes, int(mask.sum()), float(iou), float(eps)


def _reference(mask: np.ndarray, cfg: C.RedConfig, h: int, w: int) -> np.ndarray:
    """The mask the polygons are supposed to reproduce.

    Not the raw red mask: components below the area threshold were dropped on
    purpose, and counting them as polygon error would make the IoU meaningless.
    Rebuild the reference from the same contours WITHOUT simplification.
    """
    found = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours, hierarchy = found[-2], found[-1]
    ref = np.zeros((h, w), np.uint8)
    if hierarchy is None:
        return ref
    hierarchy = hierarchy[0]
    keep_outer = set()
    for i, c in enumerate(contours):
        if hierarchy[i][3] == -1 and cv2.contourArea(c) >= cfg.min_area_px:
            keep_outer.add(i)
            cv2.drawContours(ref, [c], -1, 1, cv2.FILLED)
    for i, c in enumerate(contours):
        p = hierarchy[i][3]
        if p in keep_outer and cv2.contourArea(c) >= cfg.min_hole_area_px:
            cv2.drawContours(ref, [c], -1, 0, cv2.FILLED)
    return ref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-iou", type=float, default=0.98)
    ap.add_argument("--out", default=LABELS_JSON)
    args = ap.parse_args()

    cfg = C.RedConfig.from_json(C.HSV_JSON)
    rows = C.read_index()
    records = []
    stats: dict[str, dict] = {c: {"n": 0, "with": 0, "outer": 0, "inner": 0,
                                  "iou": [], "eps": []} for c in C.CLIP_SPEC}

    for r in rows:
        clip = r["clip"]
        img = cv2.imread(C.frame_path(clip, r["filename"]))
        shapes, mask_area, iou, eps = label_frame(img, cfg, args.min_iou)
        has_gates = C.CLIP_SPEC[clip]["has_gates"]
        st = stats[clip]
        st["n"] += 1
        st["iou"].append(iou)
        st["eps"].append(eps)
        if shapes:
            st["with"] += 1
            st["outer"] += sum(1 for s in shapes if s.cls == "gate_outer")
            st["inner"] += sum(1 for s in shapes if s.cls == "gate_inner")
        records.append({
            "clip": clip,
            "filename": r["filename"],
            "split": r["split"],
            "frame_index": r["frame_index"],
            "width": r["width"],
            "height": r["height"],
            "mask_area": mask_area,
            "poly_iou": round(iou, 5),
            "eps_px": eps,
            # bg ships as a NULL image: detections there are false positives by
            # definition, and uploading them as labels would teach the wrong thing.
            "red_detected": bool(shapes) if not has_gates else None,
            "shapes": ([] if not has_gates else
                       [{"cls": s.cls, "parent": s.parent,
                         "area": round(s.area, 1),
                         "points": np.round(s.points, 1).tolist()}
                        for s in shapes]),
            "dropped_shapes": (len(shapes) if not has_gates else 0),
            "dropped_area": (mask_area if not has_gates else 0),
        })

    with open(args.out, "w") as f:
        json.dump({"hsv": cfg.__dict__, "min_iou": args.min_iou,
                   "frames": records}, f)

    print(f"{'clip':6s} {'n':>4s} {'w/shape':>8s} {'outer':>6s} {'inner':>6s} "
          f"{'IoU min':>8s} {'IoU mean':>9s} {'<min':>5s} {'eps med':>8s}")
    for clip, st in stats.items():
        iou = np.array(st["iou"])
        print(f"{clip:6s} {st['n']:4d} {st['with']:8d} {st['outer']:6d} "
              f"{st['inner']:6d} {iou.min():8.4f} {iou.mean():9.4f} "
              f"{int((iou < args.min_iou).sum()):5d} {np.median(st['eps']):8.2f}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
