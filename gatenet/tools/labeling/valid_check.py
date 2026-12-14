"""Human-check sheet for the valid split.

    python tools/labeling/valid_check.py

Writes data/review_v2/valid_check/<clip>_<frameidx>.jpg -- one file per valid
frame, original on the left and the v2 label on the right.

The right panel paints the RING mask (outer MINUS inner), which is exactly what
the network is asked to predict. It is built from labels_v2.json, so blobs the
sign filter removed simply are not there: this folder shows what will actually
be uploaded, not what was thrown away. Use data/review_v2/before_after/ to see
the removals.

Frames that ended up with no shapes at all are NULL images -- real negatives
that teach the model not to fire on red signage -- and get a NULL_ prefix so
they are easy to pull out of the listing.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C
from filter_signs import LABELS_V2, REVIEW_V2, load_frames
from review import shapes_of

OUT_DIR = os.path.join(REVIEW_V2, "valid_check")


def panel_pair(img: np.ndarray, shapes: list[C.Shape], scale: float
               ) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    vis = img.copy()
    ring = C.ring_mask(shapes, h, w)
    if ring.any():
        vis[ring > 0] = (0.45 * vis[ring > 0]
                         + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    for s in shapes:
        colour = (0, 255, 0) if s.cls == "gate_outer" else (255, 200, 0)
        cv2.polylines(vis, [np.round(s.points).astype(np.int32)], True, colour, 2)
    f = dict(fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.resize(img, None, **f), cv2.resize(vis, None, **f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V2)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()

    data = load_frames(args.labels)
    os.makedirs(args.out, exist_ok=True)
    # "labels_v4.json" -> "v4", so the header says which pass is being shown
    stem_lab = os.path.basename(args.labels)[:-5]
    version = stem_lab.split("_")[-1] if "_" in stem_lab else "v1"

    # emit in CLIP_SPEC order, then by frame index inside each clip
    order = {c: i for i, c in enumerate(C.CLIP_SPEC)}
    recs = [r for r in data["frames"] if r["split"] == "valid"]
    recs.sort(key=lambda r: (order[r["clip"]], r["frame_index"]))

    n_null = 0
    per_clip: dict[str, int] = {}
    for rec in recs:
        img = cv2.imread(C.frame_path(rec["clip"], rec["filename"]))
        shapes = shapes_of(rec)
        left, right = panel_pair(img, shapes, args.scale)
        grid = np.hstack([left, right])

        n_out = sum(1 for s in shapes if s.cls == "gate_outer")
        n_in = sum(1 for s in shapes if s.cls == "gate_inner")
        n_rm = len(rec.get("removed_blobs", []))
        is_null = not shapes
        n_null += is_null
        per_clip[rec["clip"]] = per_clip.get(rec["clip"], 0) + 1

        bar = 26
        pad = np.zeros((bar, grid.shape[1], 3), np.uint8)
        grid = np.vstack([pad, grid])
        tag = (f"{rec['filename'][:-4]}  {'NULL  ' if is_null else ''}"
               f"outer={n_out} inner={n_in}"
               + (f"  (filtered {n_rm})" if n_rm else "")
               + f"   | left: original   right: {version} ring mask")
        cv2.putText(grid, tag, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)

        stem = rec["filename"][:-4]            # already <clip>_<frameidx>
        name = ("NULL_" if is_null else "") + stem + ".jpg"
        cv2.imwrite(os.path.join(args.out, name), grid,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality])

    print(f"{len(recs)} valid frames ({n_null} NULL) -> {args.out}")
    for clip in C.CLIP_SPEC:
        if clip in per_clip:
            print(f"  {clip:6s} {per_clip[clip]:3d}")


if __name__ == "__main__":
    main()
