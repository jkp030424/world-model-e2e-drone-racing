"""Step 4b: drop red SIGNAGE blobs that the colour mask cannot tell from a gate.

    python tools/labeling/filter_signs.py --stats      # feature distributions
    python tools/labeling/filter_signs.py --montage    # before/after overlays
    python tools/labeling/filter_signs.py              # write data/labels_v2.json

Why this is needed: the clips were shot in a shopping mall whose storefront
walls are the same deep red as the gates, so no HSV threshold separates them.
What DOES separate them is shape. A gate is a 15 cm wide BAND:

  * closed -> it encloses a hole
  * cut off by the frame edge -> it is still a thin L / U / I shaped bar
  * a sign is a SOLID slab with no hole

So three features per outer blob:

  has_inner       any hole assigned to this blob
  fill_ratio      blob area / convex hull area
                  a band is mostly empty inside its own hull; a slab is not
  thick_ratio     2 * max(distance transform) / sqrt(hull area)
                  i.e. the widest bar of the blob, measured against how big the
                  blob is overall. A 1.2 m gate with a 15 cm bar sits near 0.12;
                  a solid square sits near 1.0.

The distance transform runs on a BORDER_REPLICATE-padded frame. Otherwise a
sign running off the edge of the image would be measured as if the frame edge
were its own boundary, making it look thin and surviving the filter.

Bias: keeping a sign costs one deletion in Roboflow, deleting a gate costs a
silently missing label. Every threshold here is set to KEEP when unsure.

Thresholds (fill_ratio >= 0.80 AND thick_ratio >= 0.50) were read off actual
frames, not off a distribution:

  gates measured   blur_003025 t=0.37, track_013991 t=0.38, track_014367 t=0.42,
                   track_008721 t=0.48, blur_003743 t=0.49, track_015622 t=0.49
  signs measured   track_023778 t=0.46, g23_002539 t=0.58,
                   blur_002205 t=0.66 and t=0.71

The two populations overlap around 0.46-0.49 (data/review_v2/cells/borderline.jpg
holds the four worst cases; all four turned out to be extreme close-up gate bars
running off the frame). 0.50 sits just above the highest confirmed gate, which
means the red wall at track_023778 (t=0.46) deliberately SURVIVES. That is the
intended trade: one wall left for a human to delete beats six deleted gates.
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
from prelabel import LABELS_JSON

LABELS_V2 = os.path.join(C.ROOT, "data", "labels_v2.json")
REVIEW_V2 = os.path.join(C.ROOT, "data", "review_v2")
PAD = 64


def blob_features(outer: np.ndarray, inners: list[np.ndarray], h: int, w: int
                  ) -> dict:
    """Geometry of one outer blob, measured on its own rasterisation."""
    x, y, bw, bh = cv2.boundingRect(np.round(outer).astype(np.int32))
    # crop with margin, then pad by replication so that a blob running off the
    # image edge is not artificially pinched by the frame boundary
    x0, y0 = max(0, x - 2), max(0, y - 2)
    x1, y1 = min(w, x + bw + 2), min(h, y + bh + 2)
    reg = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(reg, [np.round(outer).astype(np.int32) - [x0, y0]], 1)
    for inner in inners:
        cv2.fillPoly(reg, [np.round(inner).astype(np.int32) - [x0, y0]], 0)

    area = float(reg.sum())
    hull = cv2.convexHull(np.round(outer).astype(np.int32))
    hull_area = float(cv2.contourArea(hull))
    fill_ratio = area / hull_area if hull_area > 0 else 1.0

    # replicate only on the sides that actually sit on the image border
    left = PAD if x0 <= 0 else 0
    top = PAD if y0 <= 0 else 0
    right = PAD if x1 >= w else 0
    bottom = PAD if y1 >= h else 0
    padded = cv2.copyMakeBorder(reg, top, bottom, left, right,
                                cv2.BORDER_REPLICATE)
    padded = cv2.copyMakeBorder(padded, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    thickness = 2.0 * float(dt.max())
    scale = float(np.sqrt(hull_area)) if hull_area > 0 else 1.0
    return {
        "area": area,
        "hull_area": hull_area,
        "fill_ratio": fill_ratio,
        "thickness_px": thickness,
        "thick_ratio": thickness / scale if scale > 0 else 1.0,
        "touches_border": bool(x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h),
    }


def frame_blobs(rec: dict) -> list[dict]:
    """One entry per gate_outer, with its features and its inner indices."""
    shapes = rec["shapes"]
    outers = [(i, s) for i, s in enumerate(shapes) if s["cls"] == "gate_outer"]
    slot = {oi: k for k, (i, s) in enumerate(outers) for oi in [i]}  # noqa: B007
    # `parent` in labels.json indexes the outer list, in creation order
    out = []
    for k, (idx, s) in enumerate(outers):
        inner_idx = [j for j, t in enumerate(shapes)
                     if t["cls"] == "gate_inner" and t["parent"] == k]
        inners = [np.asarray(shapes[j]["points"], np.float32) for j in inner_idx]
        f = blob_features(np.asarray(s["points"], np.float32), inners,
                          rec["height"], rec["width"])
        f.update({"shape_index": idx, "outer_rank": k, "inner_indices": inner_idx,
                  "has_inner": bool(inner_idx)})
        out.append(f)
    return out


def classify(f: dict, fill_max: float, thick_inside: float,
             thick_border: float, keep_area: float) -> str:
    """Return "" to keep, or the reason string if this blob is signage.

    ALL conditions must hold, not any one of them. Each guard exists because a
    simpler rule was tried first and was caught deleting real gates:

    `fill_ratio` alone is useless. A gate bar cut off at both ends by the frame
    edge is a plain rectangle, so it fills its own hull at ~0.99 while being
    obviously a gate (data/review_v2/cells/fillHI_thickLO.jpg). It only earns
    its place as a cheap veto for band-shaped blobs.

    `thick_ratio` is the physically-grounded cue -- the gate band is 15 cm wide
    however the frame crops it -- but it is NOT scale-free when the frame cuts a
    bar down to a stub: a corner fragment has a small hull, so the same 15 cm
    bar scores high. Measured on frames inspected by eye:

      gates   0.37 0.38 0.42 0.46 0.48 0.49 0.49 0.54 0.54 0.56 0.56 0.60 0.62
      signs   0.46 0.58 0.66 0.71 0.87 0.99

    The two ranges overlap from 0.46 to 0.62, so no single cut is clean. Hence
    the split on `touches_border`:

      fully inside the frame -> `thick_inside` (0.55). A hole-less, hull-filling,
        compact red region wholly inside the frame has no gate explanation: an
        unoccluded gate shows its hole, and a gate whose band is merely pinched
        shut still rasterises hollow (fill ~0.33), so `fill_max` lets it through.
      running off the frame edge -> `thick_border` (0.70). This is where every
        confirmed gate in the overlap lives -- near bars filling one edge
        (band_big.jpg) and corner stubs (g23_005401 at 0.54). 0.70 clears the
        highest confirmed gate (0.62) with margin.

    The price is paid knowingly: the red wall at track_023778 (0.46) and the
    storefront at g23_002539 (0.58) SURVIVE as false gates. Deleting them would
    cost the six gates sitting between them. A surviving sign is one click for a
    human in Roboflow; a deleted gate is a label nobody ever sees again.
    """
    if f["has_inner"]:
        return ""                       # a hole is proof of a gate; never drop
    if f["area"] < keep_area:
        return ""                       # too small to be worth judging -> keep
    if f["fill_ratio"] < fill_max:
        return ""                       # band-shaped inside its hull -> gate
    thick_max = thick_border if f["touches_border"] else thick_inside
    if f["thick_ratio"] < thick_max:
        return ""
    where = "cut by frame edge" if f["touches_border"] else "fully inside frame"
    return (f"solid slab ({where}): fill_ratio={f['fill_ratio']:.2f}>={fill_max}"
            f" and thick_ratio={f['thick_ratio']:.2f}>={thick_max} "
            f"(bar width {f['thickness_px']:.0f}px)")


# --------------------------------------------------------------------------- #
def load_frames(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def cmd_stats(data: dict) -> None:
    rows = []
    for rec in data["frames"]:
        for f in frame_blobs(rec):
            f = dict(f)
            f.pop("inner_indices")
            f.update({"clip": rec["clip"], "filename": rec["filename"]})
            rows.append(f)
    os.makedirs(REVIEW_V2, exist_ok=True)
    import csv
    keys = ["clip", "filename", "outer_rank", "shape_index", "has_inner",
            "touches_border", "area", "hull_area", "fill_ratio",
            "thickness_px", "thick_ratio"]
    with open(os.path.join(REVIEW_V2, "blob_features.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})

    def show(name: str, sel: list[dict]) -> None:
        if not sel:
            print(f"{name:34s} n=0")
            return
        fr = np.array([s["fill_ratio"] for s in sel])
        tr = np.array([s["thick_ratio"] for s in sel])
        print(f"{name:34s} n={len(sel):4d} | fill "
              f"p5={np.percentile(fr, 5):.2f} p25={np.percentile(fr, 25):.2f} "
              f"p50={np.percentile(fr, 50):.2f} p75={np.percentile(fr, 75):.2f} "
              f"p95={np.percentile(fr, 95):.2f} | thick "
              f"p5={np.percentile(tr, 5):.2f} p25={np.percentile(tr, 25):.2f} "
              f"p50={np.percentile(tr, 50):.2f} p75={np.percentile(tr, 75):.2f} "
              f"p95={np.percentile(tr, 95):.2f}")

    print(f"{len(rows)} outer blobs\n")
    show("has_inner (definitely a gate)", [r for r in rows if r["has_inner"]])
    show("no inner, inside frame", [r for r in rows
                                    if not r["has_inner"] and not r["touches_border"]])
    show("no inner, touches border", [r for r in rows
                                      if not r["has_inner"] and r["touches_border"]])
    print()
    for clip in C.CLIP_SPEC:
        sel = [r for r in rows if r["clip"] == clip and not r["has_inner"]]
        show(f"  no inner / {clip}", sel)


def overlay(img: np.ndarray, keep: list, drop: list, scale: float) -> np.ndarray:
    vis = img.copy()
    for pts, _ in keep:
        cv2.fillPoly(vis, [np.round(pts).astype(np.int32)], (0, 200, 0))
    for pts, _ in drop:
        cv2.fillPoly(vis, [np.round(pts).astype(np.int32)], (0, 0, 255))
    vis = cv2.addWeighted(vis, 0.55, img, 0.45, 0)
    for pts, lab in keep + drop:
        c = np.round(pts).astype(np.int32)
        cv2.polylines(vis, [c], True, (255, 255, 255), 2)
        if lab:
            p = c[c[:, 1].argmin()]
            cv2.putText(vis, lab, (int(p[0]), max(18, int(p[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def cmd_montage(data: dict, args) -> None:
    out_dir = os.path.join(REVIEW_V2, "before_after")
    os.makedirs(out_dir, exist_ok=True)
    # collect every affected frame first, then spread the sample over the clips
    hits = []
    for rec in data["frames"]:
        blobs = frame_blobs(rec)
        drops = [(b, classify(b, args.fill_max, args.thick_inside,
                              args.thick_border, args.keep_area))
                 for b in blobs]
        if any(r for _, r in drops):
            hits.append((rec, drops))
    chosen = []
    per_clip: dict[str, list] = {}
    for rec, drops in hits:
        per_clip.setdefault(rec["clip"], []).append((rec, drops))
    while len(chosen) < args.n and any(per_clip.values()):
        for clip in list(per_clip):
            bucket = per_clip[clip]
            if not bucket or len(chosen) >= args.n:
                continue
            chosen.append(bucket.pop(len(bucket) // 2))

    picked = 0
    for rec, drops in chosen:
        img = cv2.imread(C.frame_path(rec["clip"], rec["filename"]))
        shapes = rec["shapes"]
        keep, drop = [], []
        for b, reason in drops:
            pts = np.asarray(shapes[b["shape_index"]]["points"], np.float32)
            lab = (f"f{b['fill_ratio']:.2f} t{b['thick_ratio']:.2f}"
                   + ("" if not b["has_inner"] else " +hole"))
            (drop if reason else keep).append((pts, lab))
        before = overlay(img, keep + drop, [], args.scale)
        after = overlay(img, keep, drop, args.scale)
        cv2.putText(before, "BEFORE", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 0), 2)
        cv2.putText(after, "AFTER  red = removed", (8, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        grid = np.hstack([before, after])
        p = os.path.join(out_dir, f"{rec['clip']}_{rec['filename'][:-4]}.jpg")
        cv2.imwrite(p, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        picked += 1
    print(f"{picked} before/after pairs -> {out_dir}")


def cmd_apply(data: dict, args) -> None:
    removed_total = 0
    per_clip: dict[str, dict] = {c: {"outer": 0, "removed": 0, "frames": 0,
                                     "frames_hit": 0} for c in C.CLIP_SPEC}
    for rec in data["frames"]:
        per_clip[rec["clip"]]["frames"] += 1
        blobs = frame_blobs(rec)
        per_clip[rec["clip"]]["outer"] += len(blobs)
        kill_shapes: set[int] = set()
        removed = []
        for b in blobs:
            reason = classify(b, args.fill_max, args.thick_inside,
                              args.thick_border, args.keep_area)
            if not reason:
                continue
            kill_shapes.add(b["shape_index"])
            kill_shapes.update(b["inner_indices"])   # orphaned holes go too
            removed.append({
                "area": round(b["area"], 1),
                "fill_ratio": round(b["fill_ratio"], 4),
                "thick_ratio": round(b["thick_ratio"], 4),
                "thickness_px": round(b["thickness_px"], 1),
                "touches_border": b["touches_border"],
                "reason": reason,
            })
        if removed:
            per_clip[rec["clip"]]["removed"] += len(removed)
            per_clip[rec["clip"]]["frames_hit"] += 1
            removed_total += len(removed)
        kept = [s for i, s in enumerate(rec["shapes"]) if i not in kill_shapes]
        # `parent` indexes the OUTER list, so it has to be renumbered after a drop
        old_outers = [i for i, s in enumerate(rec["shapes"])
                      if s["cls"] == "gate_outer"]
        remap = {}
        new_rank = 0
        for rank, idx in enumerate(old_outers):
            if idx in kill_shapes:
                continue
            remap[rank] = new_rank
            new_rank += 1
        for s in kept:
            if s["cls"] == "gate_inner":
                s["parent"] = remap.get(s["parent"], -1)
        rec["shapes"] = kept
        rec["removed_blobs"] = removed

    data["sign_filter"] = {"fill_max": args.fill_max,
                           "thick_inside": args.thick_inside,
                           "thick_border": args.thick_border,
                           "keep_area": args.keep_area, "pad_px": PAD}
    with open(args.out, "w") as f:
        json.dump(data, f)

    print(f"{'clip':6s} {'outer':>6s} {'removed':>8s} {'%':>6s} {'frames hit':>11s}")
    for clip, st in per_clip.items():
        print(f"{clip:6s} {st['outer']:6d} {st['removed']:8d} "
              f"{st['removed'] / max(st['outer'], 1):6.1%} "
              f"{st['frames_hit']:5d}/{st['frames']:<5d}")
    print(f"\n{removed_total} blobs removed -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_JSON)
    ap.add_argument("--out", default=LABELS_V2)
    # Calibrated by eye, see classify() and data/review_v2/cells/.
    ap.add_argument("--fill-max", type=float, default=0.80)
    ap.add_argument("--thick-inside", type=float, default=0.55,
                    help="thickness cut for blobs wholly inside the frame")
    ap.add_argument("--thick-border", type=float, default=0.70,
                    help="thickness cut for blobs running off the frame edge; "
                         "deliberately slack, cut-off gates live here")
    ap.add_argument("--keep-area", type=float, default=4000.0,
                    help="blobs smaller than this are kept no matter what")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--scale", type=float, default=0.42)
    args = ap.parse_args()

    data = load_frames(args.labels)
    if args.stats:
        cmd_stats(data)
        return
    if args.montage:
        cmd_montage(data, args)
        return
    cmd_apply(data, args)


if __name__ == "__main__":
    main()
