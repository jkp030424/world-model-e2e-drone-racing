"""The red-wall frame filter from gatenet, re-pointed at predicted masks.

gatenet/tools/labeling/exclude_frames.py built excluded_v6.csv from *labelled
polygons*: it measured each gate_outer polygon against its convex hull and
dropped the frame when a blob was too hull-filling to be a bare 15 cm band.
Freshly extracted frames have no labels, so the same two rules are applied to
the connected components of GateNet's own prediction instead -- a component
plays the role of a gate_outer, and a contour hole plays the role of a
gate_inner. Thresholds are copied verbatim so the cut lands in the same place.
"""

from __future__ import annotations

import cv2
import numpy as np

# exclude_frames.py THRESHOLDS
HOLE_FILL = 0.45
BLOCK_AREA = 25000.0
BLOCK_FILL = 0.65
MIN_HOLE_AREA = 50.0     # a predicted hole this small is ragged edge, not a gate opening
MIN_BLOB_AREA = 100.0    # ignore speckle


def blobs(mask: np.ndarray, min_hole_area: float = MIN_HOLE_AREA,
          min_blob_area: float = MIN_BLOB_AREA) -> list[dict]:
    """Per connected component: area, hull_area, fill_ratio, has_inner, border."""
    b = (mask > 0).astype(np.uint8)
    h, w = b.shape
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    out = []
    for i in range(1, n_lab):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < min_blob_area:
            continue
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        comp = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hier = hier[0]
        ext = max((c for c, hh in zip(cnts, hier) if hh[3] < 0),
                  key=cv2.contourArea, default=None)
        if ext is None:
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(ext)))
        has_inner = any(hh[3] >= 0 and cv2.contourArea(c) >= min_hole_area
                        for c, hh in zip(cnts, hier))
        out.append({
            "area": area,
            "hull_area": hull_area,
            "fill_ratio": area / hull_area if hull_area > 0 else 1.0,
            "has_inner": bool(has_inner),
            "touches_border": bool(x <= 0 or y <= 0 or x + bw >= w or y + bh >= h),
        })
    return out


def frame_reasons(bl: list[dict], hole_fill: float = HOLE_FILL,
                  block_area: float = BLOCK_AREA,
                  block_fill: float = BLOCK_FILL) -> list[tuple[str, str]]:
    """[] means the frame looks clean. Mirrors exclude_frames.frame_reasons."""
    out = []
    for b in bl:
        if b["has_inner"]:
            if b["fill_ratio"] >= hole_fill:
                out.append(("wall_fused_gate",
                            f"gate with hole but fill_ratio={b['fill_ratio']:.2f}"
                            f">={hole_fill} (bare gate 0.28-0.35), "
                            f"area={b['area']:.0f}"))
        elif b["area"] >= block_area and b["fill_ratio"] >= block_fill:
            out.append(("solid_red_block",
                        f"no hole, area={b['area']:.0f}>={block_area:.0f}, "
                        f"fill_ratio={b['fill_ratio']:.2f}>={block_fill}"
                        + (", cut by frame edge" if b["touches_border"]
                           else ", fully inside frame")))
    return out


def verdict(mask: np.ndarray, **kw) -> tuple[str, str, list[dict]]:
    bl = blobs(mask)
    pairs = frame_reasons(bl, **kw)
    return ("+".join(sorted({r for r, _ in pairs})),
            "; ".join(d for _, d in pairs), bl)
