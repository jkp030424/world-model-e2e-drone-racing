"""Step 4c: drop small compact red OBJECTS (fire extinguishers, posters, ...).

    python tools/labeling/filter_objects.py --montage   # inspect first
    python tools/labeling/filter_objects.py             # write labels_v3.json

v2 removed red SIGNAGE: big solid slabs. What is left over are small red things
scattered through a shopping mall -- fire extinguishers, hydrant boxes, burger
adverts, a shopper's red jacket. They are all compact lumps.

A gate is never a compact lump. Far away it is a thin bar, or it is closed and
shows a hole. So the rule is a conjunction of five cheap tests:

    no hole                  a hole is proof of a gate
    does not touch the edge  a bar cut by the frame can look like anything;
                             only judge blobs the frame shows in full
    area < max_area          big things were v2's job
    aspect < max_aspect      minAreaRect major/minor -- "뭉툭한" vs a thin bar
    fill_ratio >= min_fill   area / convex hull: a lump fills its hull, a bent
                             gate bar does not

That last test is the one carrying the weight, and it was added after looking
at the frames. `aspect` alone is a trap: an L-shaped gate CORNER has a nearly
square bounding rectangle (aspect ~1.1) despite being a thin band. Measured on
blobs inspected by eye:

    small compact objects   fill 0.60 .. 1.06   (median 0.76)
    gate corners / stubs    fill 0.25 .. 0.39

The gap between 0.39 and 0.60 is wide, so min_fill = 0.55 sits in clear air.

area is cut at 7000 px for the same "when unsure, keep" reason: everything
inspected above ~11000 px turned out to be a real gate corner whose hole had
pinched shut, and the 7000..11000 band is genuinely ambiguous, so it stays.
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
from filter_signs import LABELS_V2, frame_blobs, load_frames, overlay

LABELS_V3 = os.path.join(C.ROOT, "data", "labels_v3.json")
REVIEW_V3 = os.path.join(C.ROOT, "data", "review_v3")


def aspect_of(pts: np.ndarray) -> float:
    """minAreaRect major/minor -- how far from 'blunt' the blob is."""
    (_, _), (rw, rh), _ = cv2.minAreaRect(np.round(pts).astype(np.int32))
    return float(max(rw, rh) / max(min(rw, rh), 1e-6))


def classify(f: dict, max_area: float, max_aspect: float, min_fill: float) -> str:
    """Return "" to keep, or the reason string if this blob is a stray object."""
    if f["has_inner"]:
        return ""
    if f["touches_border"]:
        return ""
    if f["area"] >= max_area:
        return ""
    if f["aspect"] >= max_aspect:
        return ""                       # thin bar -> could be a distant gate
    if f["fill_ratio"] < min_fill:
        return ""                       # hollow / bent -> gate-shaped
    return (f"compact object: area={f['area']:.0f}<{max_area:.0f}, "
            f"aspect={f['aspect']:.2f}<{max_aspect}, "
            f"fill_ratio={f['fill_ratio']:.2f}>={min_fill}, "
            f"no hole, clear of the frame edge")


def blobs_with_aspect(rec: dict) -> list[dict]:
    out = frame_blobs(rec)
    for b in out:
        b["aspect"] = aspect_of(rec["shapes"][b["shape_index"]]["points"])
    return out


def cmd_montage(data: dict, args) -> None:
    out_dir = os.path.join(REVIEW_V3, "before_after")
    os.makedirs(out_dir, exist_ok=True)
    hits = []
    for rec in data["frames"]:
        drops = [(b, classify(b, args.max_area, args.max_aspect, args.min_fill))
                 for b in blobs_with_aspect(rec)]
        if any(r for _, r in drops):
            hits.append((rec, drops))
    for rec, drops in hits[:args.n]:
        img = cv2.imread(C.frame_path(rec["clip"], rec["filename"]))
        keep, drop = [], []
        for b, reason in drops:
            pts = np.asarray(rec["shapes"][b["shape_index"]]["points"], np.float32)
            lab = f"a{b['area']:.0f} r{b['aspect']:.1f} f{b['fill_ratio']:.2f}"
            (drop if reason else keep).append((pts, lab))
        grid = np.hstack([overlay(img, keep + drop, [], args.scale),
                          overlay(img, keep, drop, args.scale)])
        cv2.putText(grid, "BEFORE", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 0), 2)
        cv2.imwrite(os.path.join(out_dir, f"{rec['filename'][:-4]}.jpg"), grid,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{min(len(hits), args.n)} of {len(hits)} affected frames -> {out_dir}")


def cmd_apply(data: dict, args) -> None:
    per_clip: dict[str, dict] = {c: {"outer": 0, "removed": 0, "frames_hit": 0,
                                     "frames": 0} for c in C.CLIP_SPEC}
    total = 0
    for rec in data["frames"]:
        st = per_clip[rec["clip"]]
        st["frames"] += 1
        blobs = blobs_with_aspect(rec)
        st["outer"] += len(blobs)
        kill: set[int] = set()
        removed = []
        for b in blobs:
            reason = classify(b, args.max_area, args.max_aspect, args.min_fill)
            if not reason:
                continue
            kill.add(b["shape_index"])
            kill.update(b["inner_indices"])
            removed.append({"area": round(b["area"], 1),
                            "aspect": round(b["aspect"], 3),
                            "fill_ratio": round(b["fill_ratio"], 4),
                            "reason": reason})
        if removed:
            st["removed"] += len(removed)
            st["frames_hit"] += 1
            total += len(removed)
        kept = [s for i, s in enumerate(rec["shapes"]) if i not in kill]
        old = [i for i, s in enumerate(rec["shapes"]) if s["cls"] == "gate_outer"]
        remap, nr = {}, 0
        for rank, idx in enumerate(old):
            if idx in kill:
                continue
            remap[rank] = nr
            nr += 1
        for s in kept:
            if s["cls"] == "gate_inner":
                s["parent"] = remap.get(s["parent"], -1)
        rec["shapes"] = kept
        # keep v2's record, add v3's under its own key
        rec["removed_objects"] = removed

    data["object_filter"] = {"max_area": args.max_area,
                             "max_aspect": args.max_aspect,
                             "min_fill": args.min_fill}
    with open(args.out, "w") as f:
        json.dump(data, f)

    print(f"{'clip':6s} {'outer':>6s} {'removed':>8s} {'%':>6s} {'frames hit':>11s}")
    for clip, st in per_clip.items():
        print(f"{clip:6s} {st['outer']:6d} {st['removed']:8d} "
              f"{st['removed'] / max(st['outer'], 1):6.1%} "
              f"{st['frames_hit']:5d}/{st['frames']:<5d}")
    print(f"\n{total} blobs removed -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V2)
    ap.add_argument("--out", default=LABELS_V3)
    ap.add_argument("--max-area", type=float, default=7000.0)
    ap.add_argument("--max-aspect", type=float, default=3.0)
    ap.add_argument("--min-fill", type=float, default=0.55)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--scale", type=float, default=0.42)
    args = ap.parse_args()

    data = load_frames(args.labels)
    if args.montage:
        cmd_montage(data, args)
        return
    cmd_apply(data, args)


if __name__ == "__main__":
    main()
