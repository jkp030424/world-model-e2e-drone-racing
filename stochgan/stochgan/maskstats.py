"""Domain statistics shared by the sim and real sides (and by stage 2).

Three numbers per frame, chosen because they are what the domain gap actually
shows up in: how much of the image is gate, how many gates, and how thick the
band is. Thickness uses the same 2*max(distance transform) convention as
gatenet's tools/labeling/filter_signs.blob_features.
"""

from __future__ import annotations

import cv2
import numpy as np


def frame_stats(m: np.ndarray) -> dict:
    """One 64x64 (or any size) binary mask -> pixel_ratio, n_blobs, per-blob rows.

    Each blob also carries `extent` (longer side of its bounding box) so that
    thickness can be read as a fraction of apparent gate size. A gate twice as
    far away has half the thickness AND half the extent, so thickness/extent
    separates "the band really is thicker" from "the gates are just closer".
    """
    b = (m > 0).astype(np.uint8)
    h, w = b.shape
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    blobs = []
    for i in range(1, n_lab):
        x, y, bw, bh, area = stats[i]
        comp = (lab == i).astype(np.uint8)
        dt = cv2.distanceTransform(cv2.copyMakeBorder(comp, 1, 1, 1, 1,
                                                      cv2.BORDER_CONSTANT, value=0),
                                   cv2.DIST_L2, 5)
        blobs.append({"thickness": 2.0 * float(dt.max()),
                      "extent": float(max(bw, bh)), "area": int(area),
                      "border": bool(x == 0 or y == 0 or x + bw == w or y + bh == h)})
    return {"pixel_ratio": float(b.mean()), "n_blobs": int(n_lab - 1), "blobs": blobs}


def dataset_stats(masks: np.ndarray) -> dict:
    """(N, H, W) binary -> per-frame arrays + pooled per-blob measures."""
    ratio = np.empty(len(masks), np.float64)
    nblob = np.empty(len(masks), np.int32)
    thick: list[float] = []
    tr_all: list[float] = []
    tr_in: list[float] = []
    for i, m in enumerate(masks):
        s = frame_stats(m)
        ratio[i] = s["pixel_ratio"]
        nblob[i] = s["n_blobs"]
        for bl in s["blobs"]:
            thick.append(bl["thickness"])
            if bl["extent"] >= 4:          # below 4 px the ratio is pure quantisation
                tr_all.append(bl["thickness"] / bl["extent"])
                if not bl["border"]:
                    tr_in.append(bl["thickness"] / bl["extent"])
    return {"pixel_ratio": ratio, "n_blobs": nblob,
            "thickness": np.asarray(thick, np.float64),
            "thickness_ratio": np.asarray(tr_all, np.float64),
            "thickness_ratio_interior": np.asarray(tr_in, np.float64)}


def describe(a: np.ndarray) -> dict:
    if len(a) == 0:
        return {"n": 0}
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std()),
            "p5": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4])}


def summarize(masks: np.ndarray) -> dict:
    s = dataset_stats(masks)
    out = {k: describe(v.astype(np.float64)) for k, v in s.items()}
    out["n_blobs"]["hist"] = {int(k): int(v) for k, v in
                              zip(*np.unique(s["n_blobs"], return_counts=True))}
    out["empty_frac"] = float((s["pixel_ratio"] == 0).mean())
    return out
