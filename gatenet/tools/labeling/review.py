"""Step 6: human-review material.

    python tools/labeling/review.py

Produces
  data/review/<clip>_preview.mp4   sampled frames with the ring mask
                                   (outer area MINUS inner area) painted over
                                   them, which is exactly what the network will
                                   be asked to predict
  data/report.csv                  every frame that looks wrong, one row per
                                   reason so the list can be sorted by reason

Suspicion rules (from the spec):
  no_detection      a gate clip frame where nothing survived
  many_inners       3 or more holes -- there are at most 2 gates in frame
  outer_no_inner    a red blob with no hole, FULLY INSIDE the frame: nothing
                    legitimately explains that, so it is probably a red sign
  outer_no_inner_cut  same, but the blob runs off the edge -- a cut-off gate,
                    which is expected; kept as `info` so it can be counted
                    without drowning the real flags
  area_jump         mask area jumped hard against the previous sample of the
                    clip, WHILE both samples had a detection. A gate simply
                    entering or leaving the shot is not interesting; samples are
                    >1 s apart, so that happens constantly.
  red_in_bg         red found in the background clip, which is supposed to be clean

Every row carries a `severity`: `high` rows are the ones a human should open,
`info` rows are expected situations recorded for completeness.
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
from prelabel import LABELS_JSON

REPORT_FIELDS = ["clip", "filename", "split", "frame_index", "severity",
                 "reason", "detail", "n_outer", "n_inner", "mask_area", "poly_iou"]
BORDER_PX = 6


def touches_border(pts: np.ndarray, w: int, h: int) -> bool:
    return bool((pts[:, 0] <= BORDER_PX).any() or (pts[:, 1] <= BORDER_PX).any()
                or (pts[:, 0] >= w - 1 - BORDER_PX).any()
                or (pts[:, 1] >= h - 1 - BORDER_PX).any())


def shapes_of(rec: dict) -> list[C.Shape]:
    return [C.Shape(s["cls"], np.asarray(s["points"], np.float32), s["area"],
                    s["parent"]) for s in rec["shapes"]]


def preview(clip: str, recs: list[dict], fps: float, scale: float,
            review_dir: str) -> str:
    os.makedirs(review_dir, exist_ok=True)
    out = os.path.join(review_dir, f"{clip}_preview.mp4")
    writer = None
    for rec in recs:
        img = cv2.imread(C.frame_path(clip, rec["filename"]))
        h, w = img.shape[:2]
        shapes = shapes_of(rec)
        ring = C.ring_mask(shapes, h, w)
        vis = img.copy()
        if ring.any():
            vis[ring > 0] = (0.45 * vis[ring > 0]
                             + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        for s in shapes:
            colour = (0, 255, 0) if s.cls == "gate_outer" else (255, 200, 0)
            cv2.polylines(vis, [np.round(s.points).astype(np.int32)], True, colour, 2)
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tag = (f"{rec['filename']}  {rec['split']}  "
               f"out={len([s for s in shapes if s.cls == 'gate_outer'])} "
               f"in={len([s for s in shapes if s.cls == 'gate_inner'])} "
               f"IoU={rec['poly_iou']:.3f}")
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(vis, tag, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    if writer is not None:
        writer.release()
    return out


def audit(recs: list[dict], area_ratio: float) -> list[dict]:
    rows: list[dict] = []
    prev_area = None
    for rec in recs:
        clip = rec["clip"]
        has_gates = C.CLIP_SPEC[clip]["has_gates"]
        shapes = shapes_of(rec)
        outers = [s for s in shapes if s.cls == "gate_outer"]
        inners = [s for s in shapes if s.cls == "gate_inner"]
        w, h = rec["width"], rec["height"]

        def flag(reason: str, detail: str, severity: str = "high") -> None:
            rows.append({"clip": clip, "filename": rec["filename"],
                         "split": rec["split"], "frame_index": rec["frame_index"],
                         "severity": severity, "reason": reason, "detail": detail,
                         "n_outer": len(outers), "n_inner": len(inners),
                         "mask_area": rec["mask_area"],
                         "poly_iou": rec["poly_iou"]})

        if has_gates and not outers:
            flag("no_detection", "gate clip but nothing red survived")
        if len(inners) >= 3:
            flag("many_inners", f"{len(inners)} holes, at most 2 gates expected")
        for i, o in enumerate(outers):
            if any(s.parent == i for s in inners):
                continue
            if touches_border(o.points, w, h):
                flag("outer_no_inner_cut",
                     f"area={o.area:.0f}px, runs off the frame edge "
                     f"-> cut-off gate, hole not visible", "info")
            else:
                flag("outer_no_inner",
                     f"area={o.area:.0f}px, fully inside the frame "
                     f"-> probably a red sign/poster, not a gate")
        # filter_signs.py writes this; absent in a v1 labels.json
        for rm in rec.get("removed_blobs", []):
            flag("removed_blob",
                 f"area={rm['area']:.0f}px {rm['reason']}", "info")
        if not has_gates and rec.get("red_detected"):
            flag("red_in_bg",
                 f"{rec['dropped_shapes']} blob(s), {rec['dropped_area']}px "
                 f"(shipped as a null image anyway)")
        area = rec["mask_area"]
        if prev_area is not None:
            lo, hi = min(area, prev_area), max(area, prev_area)
            # both samples must already contain a gate-sized blob: a gate simply
            # entering or leaving the shot between two samples is not a defect.
            if lo >= C.RedConfig().min_area_px and hi / lo >= area_ratio:
                flag("area_jump", f"{prev_area} -> {area} px vs previous sample")
        prev_area = area
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_JSON)
    ap.add_argument("--report", default=C.REPORT_CSV)
    ap.add_argument("--review-dir", default=C.REVIEW_DIR)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--area-ratio", type=float, default=8.0,
                    help="flag when mask area changes by this factor or more")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    with open(args.labels) as f:
        data = json.load(f)
    by_clip: dict[str, list[dict]] = {c: [] for c in C.CLIP_SPEC}
    for rec in data["frames"]:
        by_clip[rec["clip"]].append(rec)
    for recs in by_clip.values():
        recs.sort(key=lambda r: r["frame_index"])

    rows: list[dict] = []
    for clip, recs in by_clip.items():
        if not args.no_video:
            print("wrote", preview(clip, recs, args.fps, args.scale,
                                   args.review_dir))
        rows += audit(recs, args.area_ratio)

    with open(args.report, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    high = [r for r in rows if r["severity"] == "high"]
    print(f"\n{len(rows)} flags ({len(high)} high) -> {args.report}")
    print(f"{'clip':6s} {'frames':>6s} {'susp':>5s} {'ratio':>6s} | by reason")
    reasons = sorted({r["reason"] for r in rows})
    for clip, recs in by_clip.items():
        f_names = {r["filename"] for r in high if r["clip"] == clip}
        per = {x: sum(1 for r in rows if r["clip"] == clip and r["reason"] == x)
               for x in reasons}
        print(f"{clip:6s} {len(recs):6d} {len(f_names):5d} "
              f"{len(f_names) / max(len(recs), 1):6.1%} | "
              + "  ".join(f"{k}={v}" for k, v in per.items() if v))


if __name__ == "__main__":
    main()
