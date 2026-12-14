#!/usr/bin/env python
"""Step 0: prove the COCO -> border-mask conversion before any training starts.

    python scripts/check_coco_masks.py --export data/roboflow_export_v1

Three questions, because getting any of them wrong silently poisons the whole run:

  1. Did the hole survive? A gate is a RING. If `gate_inner` were dropped (wrong
     category id, missing annotation) the mask would be a filled slab and the
     net would learn "aim at the blob", which is exactly the wrong target for
     the PnP stage.

     The test is NOT contour topology. The export mixes two annotation styles
     and only one of them produces a hole:
       (a) a filled `gate_outer` quad with a `gate_inner` quad subtracted out
           -> component has a child contour, a real hole;
       (b) a single `gate_outer` polygon that traces the rim band itself,
           outside edge and inside edge joined by a slit -> geometrically a
           correct rim, topologically a disc with NO child contour.
     169 of 327 labelled train frames use style (b), so a hole test rejects
     them all. What actually separates a rim from a slab is how much of its own
     convex hull it fills: `fill = mask pixels / convex hull area`. A rim sits
     near 0.3, a slab near 1.0. That is the test used here.

  2. Is the rim still a rim at 384x288? The input is downscaled 4.28x. A rim
     that is 6 px thick at 1640x1232 becomes 1.4 px, and the 1/16-scale head
     sees nothing at all. Test: distance transform inside the mask, per gate
     component, thickness = 2 * max(DT).

  3. Does the geometry line up? Rendered overlays, 10 per split, are the only
     way to catch an off-by-one in the letterbox offsets or a polygon that
     belongs to a different image.

Writes overlays to data/review_train_v1/ and exits non-zero if check 1 finds
anything, so a bad conversion cannot slide into training unnoticed.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.coco_data import (CLIPS, letterbox, letterbox_params, load_coco,
                            rasterise, rasterise_full)

MIN_AREA = 200          # px^2 at full res: below this a component is noise
FILL_SLAB = 0.80        # fill ratio above which a component is a slab, not a rim
OUT_DIR = os.path.join("data", "review_train_v1")


def components(mask: np.ndarray, min_area: float = MIN_AREA) -> list[dict]:
    """Per connected component: true pixel area, fill ratio, border flag, thickness.

    `area` counts mask PIXELS after punching out any child contours and AND-ing
    against the mask again -- `cv2.contourArea` of the outer contour would
    include the hole and make every ring look solid.
    """
    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP,
                             cv2.CHAIN_APPROX_SIMPLE)
    contours, hier = found[-2], found[-1]
    out = []
    if hier is None:
        return out
    h, w = mask.shape[:2]
    m8 = mask.astype(np.uint8)
    for i, c in enumerate(contours):
        if hier[0][i][3] != -1:        # a child contour == the hole itself
            continue
        if cv2.contourArea(c) < min_area:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [c], -1, 1, -1)
        child = hier[0][i][2]
        has_hole = child != -1
        while child != -1:             # punch every hole back out
            cv2.drawContours(blob, [contours[child]], -1, 0, -1)
            child = hier[0][child][0]
        blob &= m8                     # style (b): keep only real rim pixels
        area = float(blob.sum())
        if area < min_area:
            continue
        hull = cv2.contourArea(cv2.convexHull(c))
        dt = cv2.distanceTransform(blob, cv2.DIST_L2, 3)
        out.append({
            "area": area,
            "fill": area / max(hull, 1.0),
            "has_hole": bool(has_hole),
            "touches_border": bool(x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1),
            "thickness": float(2.0 * dt.max()),
            "aspect": max(cw, ch) / max(1, min(cw, ch)),
            "bbox": [int(x), int(y), int(cw), int(ch)],
        })
    return out


def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Red tint where the mask is 1, green outline on its boundary."""
    out = img.copy()
    m = mask.astype(bool)
    tint = np.zeros_like(out)
    tint[m] = (0, 0, 255)
    out = cv2.addWeighted(out, 1.0, tint, 0.45, 0)
    cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                          cv2.CHAIN_APPROX_SIMPLE)[-2]
    cv2.drawContours(out, cs, -1, (0, 255, 0), 1)
    return out


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 16), (0, 0, 0), -1)
    cv2.putText(out, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/roboflow_export_v1")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--per-split", type=int, default=10)
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    dst = (args.width, args.height)

    os.makedirs(args.out, exist_ok=True)
    report: dict = {"size": list(dst), "splits": {}}
    filled_total = 0

    for split in ("train", "valid"):
        d = os.path.join(args.export, split)
        frames = load_coco(os.path.join(d, "_annotations.coco.json"))
        s, ox, oy, cw, ch = letterbox_params((frames[0].width, frames[0].height), dst)
        print(f"\n=== {split}: {len(frames)} frames ===")
        print(f"letterbox: scale {s:.6f}  content {cw}x{ch} in {dst[0]}x{dst[1]}  "
              f"pad ({ox},{oy})")

        per_clip = collections.Counter()
        nulls = collections.Counter()
        n_outer = n_inner = 0
        filled: list[dict] = []
        fill_all: list[float] = []
        thin_full: list[tuple[float, str]] = []
        thin_small: list[tuple[float, str]] = []
        comp_small_total = 0

        for fr in frames:
            per_clip[fr.clip] += 1
            n_outer += len(fr.outer)
            n_inner += len(fr.inner)
            if fr.is_null:
                nulls[fr.clip] += 1
                continue
            full = rasterise_full(fr)
            for c in components(full):
                if c["fill"] > FILL_SLAB and not c["touches_border"]:
                    filled.append({"file": fr.orig, "clip": fr.clip, **c})
                fill_all.append(c["fill"])
                thin_full.append((c["thickness"], fr.orig))
            small = rasterise(fr, dst)
            # MIN_AREA is an area, so it has to follow the scale^2 or every
            # component would look "lost" purely because the picture shrank
            for c in components(small, MIN_AREA * s * s):
                comp_small_total += 1
                thin_small.append((c["thickness"], fr.orig))

        print(f"per clip: {dict(sorted(per_clip.items()))}")
        print(f"null frames: {sum(nulls.values())} {dict(sorted(nulls.items()))}")
        print(f"polygons: gate_outer {n_outer}  gate_inner {n_inner}")
        print(f"gate components: {len(thin_full)} at full res, "
              f"{comp_small_total} survive at {dst[0]}x{dst[1]} "
              f"(lost {len(thin_full) - comp_small_total})")
        fills = np.array(fill_all)
        print(f"fill ratio (rim ~0.3, slab ~1.0): p05 {np.percentile(fills, 5):.2f}  "
              f"median {np.median(fills):.2f}  p95 {np.percentile(fills, 95):.2f}")
        print(f"SLAB CHECK: {len(filled)} component(s) with fill > {FILL_SLAB} "
              f"not touching the border")
        for f in filled[:10]:
            print(f"   {f['file']:28s} fill {f['fill']:.2f} area {f['area']:9.0f} "
                  f"aspect {f['aspect']:5.1f} bbox {f['bbox']}")

        thin_full.sort()
        thin_small.sort()
        print(f"rim thickness px, full res 1640x1232: "
              f"min {thin_full[0][0]:.1f} ({thin_full[0][1]})  "
              f"p05 {np.percentile([t for t, _ in thin_full], 5):.1f}  "
              f"median {np.median([t for t, _ in thin_full]):.1f}")
        print(f"rim thickness px, {dst[0]}x{dst[1]}:        "
              f"min {thin_small[0][0]:.1f} ({thin_small[0][1]})  "
              f"p05 {np.percentile([t for t, _ in thin_small], 5):.1f}  "
              f"median {np.median([t for t, _ in thin_small]):.1f}")
        sub1 = sum(1 for t, _ in thin_small if t < 1.0)
        sub2 = sum(1 for t, _ in thin_small if t < 2.0)
        print(f"  components thinner than 1 px: {sub1}  "
              f"thinner than 2 px: {sub2}  of {len(thin_small)}")

        report["splits"][split] = {
            "frames": len(frames), "per_clip": dict(per_clip),
            "nulls": dict(nulls), "n_outer": n_outer, "n_inner": n_inner,
            "letterbox": {"scale": s, "content": [cw, ch], "pad": [ox, oy]},
            "slab_components": filled,
            "fill_ratio": {"p05": float(np.percentile(fills, 5)),
                           "median": float(np.median(fills)),
                           "p95": float(np.percentile(fills, 95))},
            "components_full": len(thin_full), "components_small": comp_small_total,
            "thickness_full": {
                "min": thin_full[0][0],
                "p05": float(np.percentile([t for t, _ in thin_full], 5)),
                "median": float(np.median([t for t, _ in thin_full]))},
            "thickness_small": {
                "min": thin_small[0][0],
                "p05": float(np.percentile([t for t, _ in thin_small], 5)),
                "median": float(np.median([t for t, _ in thin_small])),
                "under_1px": sub1, "under_2px": sub2},
        }
        filled_total += len(filled)

        # ---- overlays: spread across clips, prefer labelled frames ---------- #
        picks: list = []
        labelled = [f for f in frames if not f.is_null]
        by_clip: dict[str, list] = {c: [] for c in CLIPS}
        for f in labelled:
            by_clip[f.clip].append(f)
        i = 0
        while len(picks) < args.per_split and any(by_clip.values()):
            for c in CLIPS:
                if by_clip[c] and len(picks) < args.per_split:
                    picks.append(by_clip[c].pop(len(by_clip[c]) // 2))
            i += 1
            if i > args.per_split:
                break

        sub = os.path.join(args.out, f"masks_{split}")
        os.makedirs(sub, exist_ok=True)
        tiles = []
        for fr in picks:
            img = cv2.imread(os.path.join(d, fr.file_name), cv2.IMREAD_COLOR)
            mfull = rasterise_full(fr)
            msmall = rasterise(fr, dst)
            big = overlay(img, mfull)
            lo = overlay(letterbox(img, dst), msmall)
            # side by side at a common height, full-res panel shrunk to match
            bh = 288
            bw = int(round(big.shape[1] * bh / big.shape[0]))
            pair = np.hstack([label(cv2.resize(big, (bw, bh)), f"{fr.orig} full"),
                              label(lo, f"{dst[0]}x{dst[1]}")])
            cv2.imwrite(os.path.join(sub, f"{os.path.splitext(fr.orig)[0]}.jpg"),
                        pair, [cv2.IMWRITE_JPEG_QUALITY, 92])
            tiles.append(pair)
        if tiles:
            wmax = max(t.shape[1] for t in tiles)
            tiles = [np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0))) for t in tiles]
            cv2.imwrite(os.path.join(args.out, f"sheet_masks_{split}.jpg"),
                        np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"overlays -> {sub}/ ({len(picks)}) and "
              f"{args.out}/sheet_masks_{split}.jpg")

    with open(os.path.join(args.out, "mask_check.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport -> {args.out}/mask_check.json")

    if filled_total:
        print(f"\nSTOP: {filled_total} component(s) fill more than {FILL_SLAB} of "
              f"their own convex hull, i.e. a slab rather than a rim. Inspect "
              f"them before training.", file=sys.stderr)
        return 1
    print(f"\nrim check passed: no interior component fills more than {FILL_SLAB} "
          f"of its convex hull.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
