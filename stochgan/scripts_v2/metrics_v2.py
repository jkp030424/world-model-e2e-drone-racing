"""Metric definitions shared by every v2 script, so no two disagree.

Every definition here is the one v1's analysis used (scripts/analyze_small_blobs.py,
scripts/eval_v0.py, stochgan/maskstats.py), lifted into one module because v2
measures the same quantities on four things -- the GateNet baseline, three sweep
runs and the long run -- and a metric that drifts between them is worse than no
metric at all.

The one genuinely new thing is `despeckle`.
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE_EDGES = [4, 8, 12, 16, 24, 10 ** 9]
SIZE_NAMES = ["4-7", "8-11", "12-15", "16-23", "24+"]
CATS = ["A_far", "B_clipped", "C_sideon"]

# one 3x3 kernel, centre zero: a convolution with this counts white 8-neighbours
NEIGH_KERNEL = np.array([[1, 1, 1],
                         [1, 0, 1],
                         [1, 1, 1]], np.uint8)


# ------------------------------------------------------------- postprocessing

def despeckle(mask: np.ndarray, min_neighbours: int = 2) -> np.ndarray:
    """Drop every white pixel with fewer than `min_neighbours` white 8-neighbours.

    One convolution, no iteration: a single pass is cheap enough to sit in the
    flight loop and is all the measured failure needs -- 85% of the generator's
    fake blobs are <=3 px (ANALYSIS_SMALL_BLOBS.md section 4), and an isolated
    pixel or a diagonal pair has 0-1 neighbours while any pixel of a 2-3 px
    gate band has at least 2.

    Deliberately NOT a morphological opening. Opening erodes then dilates, so
    it shortens the band's ends and reshapes corners; this touches nothing that
    has two neighbours, so a band that survives is bit-identical.

    Takes and returns (H,W) or (N,H,W) in {0,1}.
    """
    b = (mask > 0).astype(np.uint8)
    if b.ndim == 2:
        n = cv2.filter2D(b, cv2.CV_8U, NEIGH_KERNEL, borderType=cv2.BORDER_CONSTANT)
        return (b & (n >= min_neighbours)).astype(np.uint8)
    return np.stack([despeckle(x, min_neighbours) for x in b])


# ------------------------------------------------------------------ geometry

def size_bucket(ext: float) -> int | None:
    for i, (lo, hi) in enumerate(zip(SIZE_EDGES[:-1], SIZE_EDGES[1:])):
        if lo <= ext < hi:
            return i
    return None


def thickness(mask: np.ndarray) -> float:
    """2 * max(distance transform) -- gatenet's blob_features convention."""
    if not mask.any():
        return 0.0
    m = mask.astype(np.uint8)
    dt = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1,
                                                  cv2.BORDER_CONSTANT, value=0),
                               cv2.DIST_L2, 5)
    return 2.0 * float(dt.max())


def touches_edge(x, y, w, h, size, blank) -> bool:
    """Left/right image border, or the live-area boundary at the letterbox."""
    return bool(x == 0 or x + w == size or y <= blank or y + h - 1 >= size - blank - 1)


def has_hole(comp: np.ndarray, min_area: float = 1.0) -> bool:
    """Does this component enclose background? (a gate ring does; a bar does not)"""
    cnts, hier = cv2.findContours(comp.astype(np.uint8), cv2.RETR_CCOMP,
                                  cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    return any(hier[0][j][3] != -1 and cv2.contourArea(cnts[j]) >= min_area
               for j in range(len(cnts)))


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame IoU; two empty frames count as 1.0, as in eval_v0.py."""
    a = a.reshape(len(a), -1) > 0
    b = b.reshape(len(b), -1) > 0
    inter = (a & b).sum(1)
    union = (a | b).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def tolerant(a: np.ndarray, b: np.ndarray, r: int = 1) -> dict:
    """IoU and precision/recall with r-pixel slack.

    Strict IoU is brutal on a 2-3 px band: one pixel of shift scores ~0.33
    while the gate is in exactly the right place. Dilating both sides separates
    "the gate moved or vanished" from "the edge shifted by a pixel".
    """
    k = np.ones((2 * r + 1,) * 2, np.uint8)
    ad = np.stack([cv2.dilate(x.astype(np.uint8), k) for x in a]) > 0
    bd = np.stack([cv2.dilate(x.astype(np.uint8), k) for x in b]) > 0
    af, bf = a.reshape(len(a), -1) > 0, b.reshape(len(b), -1) > 0
    prec = (bf & ad.reshape(len(a), -1)).sum(1) / np.maximum(bf.sum(1), 1)
    rec = (af & bd.reshape(len(b), -1)).sum(1) / np.maximum(af.sum(1), 1)
    return {"radius": r,
            "iou_dilated": float(iou(ad.astype(np.uint8), bd.astype(np.uint8)).mean()),
            "precision": float(prec.mean()), "recall": float(rec.mean())}


# ---------------------------------------------------------------- fake blobs

def fake_blobs(inp: np.ndarray, out: np.ndarray, size: int, blank: int,
               k_dilate: int = 1) -> dict:
    """Output components overlapping no input component -- things invented.

    The input is dilated by 1 px first so a band that grew outward by a pixel
    is not counted as a new object; only genuinely detached ink is.

    `inp` is (N,H,W); `out` is (N,H,W) or (draws,N,H,W).
    """
    o4 = out if out.ndim == 4 else out[None]
    per_frame, sizes, edge = [], [], []
    ker = np.ones((2 * k_dilate + 1,) * 2, np.uint8)
    for i in range(len(inp)):
        src = cv2.dilate((inp[i] > 0).astype(np.uint8), ker) > 0
        for d in range(len(o4)):
            n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(
                (o4[d, i] > 0).astype(np.uint8), 8)
            cnt = 0
            for k in range(1, n_lab):
                comp = lab == k
                if (comp & src).any():
                    continue
                x, y, bw, bh, _ = stt[k]
                cnt += 1
                sizes.append(max(bw, bh))
                edge.append(touches_edge(x, y, bw, bh, size, blank))
            per_frame.append(cnt)
    s = np.asarray(sizes, float)
    return {"per_frame_mean": float(np.mean(per_frame)),
            "per_frame_median": float(np.median(per_frame)),
            "per_frame_p95": float(np.percentile(per_frame, 95)),
            "frac_frames_clean": float(np.mean(np.asarray(per_frame) == 0)),
            "total": int(len(s)),
            "extent_p50": float(np.median(s)) if len(s) else None,
            "extent_p95": float(np.percentile(s, 95)) if len(s) else None,
            "frac_le_3px": float((s <= 3).mean()) if len(s) else None,
            "frac_ge_8px": float((s >= 8).mean()) if len(s) else None,
            "frac_touching_edge": float(np.mean(edge)) if edge else None}


# ------------------------------------------------------- per-bucket thickness

def blob_rows(masks: np.ndarray, size: int, blank: int) -> np.ndarray:
    """(extent, thickness, area, edge, hole) per blob >= 4 px, pooled."""
    rows = []
    for m in masks:
        b = (m > 0).astype(np.uint8)
        n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(b, 8)
        for k in range(1, n_lab):
            x, y, bw, bh, area = stt[k]
            ext = max(bw, bh)
            if size_bucket(ext) is None:
                continue
            comp = (lab == k)
            rows.append((ext, thickness(comp), area,
                         float(touches_edge(x, y, bw, bh, size, blank)),
                         float(has_hole(comp))))
    return np.asarray(rows, float) if rows else np.zeros((0, 5))


def thickness_by_bucket(rows: np.ndarray) -> dict:
    """extent bucket -> n, mean thickness, mean thickness/extent, hole rate, edge rate."""
    out = {}
    for bi, bn in enumerate(SIZE_NAMES):
        lo, hi = SIZE_EDGES[bi], SIZE_EDGES[bi + 1]
        s = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
        out[bn] = {"n": int(len(s))}
        if len(s):
            out[bn].update({
                "thickness": float(s[:, 1].mean()),
                "thickness_ratio": float((s[:, 1] / s[:, 0]).mean()),
                "extent_p50": float(np.median(s[:, 0])),
                "hole_rate": float(s[:, 4].mean()),
                "edge_rate": float(s[:, 3].mean())})
    return out


# --------------------------------------------------- thickness CHANGE ratio

def thickness_change_table(rows: list[dict], cats=None, buckets=None) -> dict:
    """(category, size bucket) -> how much thinner/thicker the band got.

    This is the quantity that is comparable between the generator and GateNet.
    Absolute thickness per size bucket is not: the sim's small blobs are mostly
    clipped fragments of a NEAR gate, whose distance transform is large, while
    the real set's small blobs are mostly genuinely small gates. So sim and real
    differ at a given apparent size by composition, not by error, and matching
    them would be matching the wrong thing. What both pipelines can be held to
    is "do not change the thickness of the blob in front of you".

    Each row needs: cat, bucket, thick_in, thick_out_draws (list, one entry per
    noise draw; length 1 for a deterministic pipeline like GateNet).

    Two summaries, because they answer different questions:
      ratio_of_means   mean(thick_out) / mean(thick_in) over every (blob, draw).
                       A deleted blob contributes thick_out = 0, so this mixes
                       deletion into the number.
      mean_of_ratios   mean of thick_out/thick_in over the pairs that SURVIVED.
                       Deletion is criterion 2's job, so this is the one to
                       judge thinning on -- it answers "of the bands that are
                       still there, how much did their thickness move".
    """
    cats = CATS if cats is None else cats
    buckets = SIZE_NAMES if buckets is None else buckets
    out = {}
    for cat in cats:
        out[cat] = {}
        for bi, bn in enumerate(SIZE_NAMES):
            if bn not in buckets:
                continue
            sel = [r for r in rows if r["cat"] == cat and r["bucket"] == bi]
            if not sel:
                out[cat][bn] = {"n": 0}
                continue
            tin, tout, ratios = [], [], []
            for r in sel:
                for t in r["thick_out_draws"]:
                    tin.append(r["thick_in"])
                    tout.append(t)
                    if t > 0 and r["thick_in"] > 0:
                        ratios.append(t / r["thick_in"])
            out[cat][bn] = {
                "n": len(sel), "n_pairs": len(tin), "n_survivors": len(ratios),
                "thick_in": float(np.mean(tin)),
                "thick_out": float(np.mean(tout)),
                "ratio_of_means": float(np.mean(tout) / max(np.mean(tin), 1e-9)),
                "mean_of_ratios": float(np.mean(ratios)) if ratios else None}
    return out


def pooled_thickness_change(rows: list[dict], key: str | None = None) -> dict:
    """Same two summaries over every row (optionally filtered by a flag key)."""
    sel = [r for r in rows if key is None or r.get(key)]
    tin, tout, ratios = [], [], []
    for r in sel:
        for t in r["thick_out_draws"]:
            tin.append(r["thick_in"])
            tout.append(t)
            if t > 0 and r["thick_in"] > 0:
                ratios.append(t / r["thick_in"])
    if not tin:
        return {"n": 0}
    return {"n": len(sel), "n_pairs": len(tin), "n_survivors": len(ratios),
            "thick_in": float(np.mean(tin)), "thick_out": float(np.mean(tout)),
            "ratio_of_means": float(np.mean(tout) / max(np.mean(tin), 1e-9)),
            "mean_of_ratios": float(np.mean(ratios)) if ratios else None}


def frame_shape_stats(masks: np.ndarray) -> dict:
    """Per-frame blob counts and pixel ratio -- the domain-level numbers."""
    n = []
    for m in masks:
        n.append(cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)[0] - 1)
    n = np.asarray(n)
    px = (masks.reshape(len(masks), -1) > 0).mean(1)
    return {"pixel_ratio": float(px.mean()),
            "blobs_per_frame": float(n.mean()),
            "one_blob_frac": float((n == 1).mean()),
            "frac_blobs_lt_12px": None,          # filled by the caller if wanted
            "n_blobs_hist": {int(k): int(v) for k, v in
                             zip(*np.unique(n, return_counts=True))}}
