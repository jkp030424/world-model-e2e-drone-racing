#!/usr/bin/env python
"""Every blob the label pipeline deleted between the HSV prelabel and the export.

    python scripts/review_removed.py --dry-run     # counts + CSV only
    python scripts/review_removed.py               # + data/review_removed/*.jpg

Read-only with respect to runs/, checkpoints and every labels_*.json.

Why: a removed blob was assumed to be a false positive the review cleaned up.
That assumption is wrong at least once -- in track_003576 the blob deleted at
the top-left is the TOP BAR of the gate the camera is passing under, not a
ceiling banner. A deleted gate bar is a silently missing label, which is the
expensive kind of error, so every removal gets looked at.

STAGES. A blob is attributed to the first stage whose mask no longer contains
it:

  sign_filter     labels.json      -> labels_v2.json   (filter_signs.py)
  object_filter   labels_v2.json   -> labels_v3.json   (filter_objects.py)
  v5_v6_merge     labels_v3.json   -> labels_v6.json   (build_v5/build_v6)
  roboflow_manual labels_v6.json   -> the COCO export  (deleted by hand)

  inner_added     a special case checked FIRST: the blob sits inside a gate
                  that the final label still has. Nothing was deleted -- a
                  gate_inner hole was added, and punching that hole out of the
                  border mask leaves exactly this shape. Not a lost gate.

Three label chains feed the export and they must not be mixed up: the base
frames (labels.json), the track top-up (labels_add_v1.json) and the valid
top-up (labels_addv_v1.json). Reading only labels.json -- which is what an
earlier pass of this analysis did -- silently skips every add_/addv_ frame and
undercounts the removals by more than half.

SELECTION. A blob is reported when it is >= 6000 px, or when it touches the
frame edge and is >= 1000 px. The edge clause is the point of the exercise: a
gate bar directly over the camera is cut by the frame and can be small. The
1000 px floor only suppresses rasterisation slivers along shared rims -- the
result is identical for any floor between 500 and 2000.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.coco_data import load_coco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EXPORT = os.path.join(DATA, "roboflow_export_v1")
OUT_DIR = os.path.join(DATA, "review_removed")
CSV_PATH = os.path.join(DATA, "review_removed.csv")

BIG_AREA = 6000          # report any blob at least this big
EDGE_AREA = 1000         # ... or this big if it touches the frame edge
GONE = 0.30              # a blob is "gone" at a stage if <30% of it survives
INSIDE = 0.70            # ... and "inside" a final gate if >70% of it is

MASK = (255, 235, 0)     # cyan; the gates are red so a red tint is invisible
BOX = (0, 165, 255)      # orange dashed box on the removed blob
FONT = cv2.FONT_HERSHEY_DUPLEX

# v1 of each chain, then the shared post-filter snapshots
CHAINS_V1 = ("labels.json", "labels_add_v1.json", "labels_addv_v1.json")
CHAINS_V2 = ("labels_v2.json", "labels_add_v2.json", "labels_addv_v2.json")
CHAINS_V3 = ("labels_v3.json", "labels_add_v3.json", "labels_addv_v3.json")
CHAIN_V6 = ("labels_v6.json",)


# --------------------------------------------------------------------------- #
def load_stage(files) -> dict:
    """{filename: (outer polys, inner polys)} merged over a list of label files."""
    out = {}
    for fn in files:
        path = os.path.join(DATA, fn)
        with open(path) as f:
            j = json.load(f)
        for rec in j["frames"]:
            o, i = [], []
            for s in rec["shapes"]:
                a = np.asarray(s["points"], np.float64).reshape(-1, 2)
                (o if s["cls"] == "gate_outer" else i).append(a)
            out[rec["filename"]] = (o, i)
    return out


def load_reasons(files) -> dict:
    """{filename: [blob dicts]} -- the reason each filter recorded at the time.

    filter_signs.py and filter_objects.py both write the blob they dropped,
    with the feature values that decided it, into `removed_blobs` /
    `removed_objects`. That is the authoritative record; the mask differencing
    above only says WHICH stage, this says WHY. Matched back to a component by
    area, the only field the two representations share.
    """
    out: dict = {}
    for fn in files:
        with open(os.path.join(DATA, fn)) as f:
            j = json.load(f)
        for rec in j["frames"]:
            got = out.setdefault(rec["filename"], [])
            for key, stage in (("removed_blobs", "sign_filter"),
                               ("removed_objects", "object_filter")):
                for b in rec.get(key) or []:
                    d = dict(b)
                    d["stage"] = stage
                    got.append(d)
    return out


def match_reason(entries, area: int, tol: float = 0.03):
    """Closest recorded blob to `area`, within `tol` relative or 300 px."""
    best, best_d = None, None
    for e in entries:
        d = abs(float(e.get("area", -1)) - area)
        if d <= max(300.0, tol * area) and (best_d is None or d < best_d):
            best, best_d = e, d
    return best


def fill(outer, inner, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    if outer:
        cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in outer], 1)
    if inner:
        cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in inner], 0)
    return m


def frame_path(orig: str) -> str:
    stem = os.path.splitext(orig)[0]
    for p in ("addv_", "add_"):
        if stem.startswith(p):
            stem = stem[len(p):]
            break
    return os.path.join(DATA, "frames", stem.rsplit("_", 1)[0], orig)


def overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    out = img.copy()
    if mask.any():
        tint = np.zeros_like(img)
        tint[:] = MASK
        sel = mask.astype(bool)
        out[sel] = cv2.addWeighted(img, 1 - alpha, tint, alpha, 0)[sel]
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, MASK, 4)
    return out


def dashed_rect(img: np.ndarray, p0, p1, colour=BOX, thick: int = 6,
                dash: int = 34) -> None:
    """A dashed rectangle. Solid would read as part of the label overlay."""
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, dash * 2):
        xe = min(x + dash, x1)
        cv2.line(img, (x, y0), (xe, y0), colour, thick)
        cv2.line(img, (x, y1), (xe, y1), colour, thick)
    for y in range(y0, y1, dash * 2):
        ye = min(y + dash, y1)
        cv2.line(img, (x0, y), (x0, ye), colour, thick)
        cv2.line(img, (x1, y), (x1, ye), colour, thick)


def caption(w: int, h: int, text: str, scale: float = 1.25,
            thick: int = 2) -> np.ndarray:
    strip = np.full((h, w, 3), 255, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(strip, text, ((w - tw) // 2, (h + th) // 2), FONT, scale,
                (25, 25, 25), thick, cv2.LINE_AA)
    return strip


def triptych(panels, labels, panel_w: int = 820) -> np.ndarray:
    cells = []
    for i, (p, lab) in enumerate(zip(panels, labels)):
        h, w = p.shape[:2]
        small = cv2.resize(p, (panel_w, int(round(panel_w * h / w))),
                           interpolation=cv2.INTER_AREA)
        cv2.rectangle(small, (0, 0), (small.shape[1] - 1, small.shape[0] - 1),
                      (205, 205, 205), 1)
        tile = np.vstack([small, caption(panel_w, 74, lab)])
        if i:
            cells.append(np.full((tile.shape[0], 14, 3), 255, np.uint8))
        cells.append(tile)
    fig = np.hstack(cells)
    return cv2.copyMakeBorder(fig, 14, 14, 14, 14, cv2.BORDER_CONSTANT,
                              value=(255, 255, 255))


# --------------------------------------------------------------------------- #
def attribute(comp: np.ndarray, m2, m3, m6, final_outer) -> str:
    """Which stage lost this blob. `comp` is a uint8 {0,1} component mask."""
    n = float(comp.sum())
    if n <= 0:
        return "empty"
    if float((comp & final_outer).sum()) / n > INSIDE:
        return "inner_added"
    for mask, name in ((m2, "sign_filter"), (m3, "object_filter"),
                       (m6, "v5_v6_merge")):
        if float((comp & mask).sum()) / n < GONE:
            return name
    return "roboflow_manual"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--big-area", type=int, default=BIG_AREA)
    ap.add_argument("--edge-area", type=int, default=EDGE_AREA)
    ap.add_argument("--panel", type=int, default=820)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    v1 = load_stage(CHAINS_V1)
    v2 = load_stage(CHAINS_V2)
    v3 = load_stage(CHAINS_V3)
    v6 = load_stage(CHAIN_V6)
    reasons = load_reasons(CHAINS_V3)     # v3 carries both filters' records

    split_of, frames = {}, {}
    for sp in ("train", "valid"):
        for fr in load_coco(os.path.join(EXPORT, sp, "_annotations.coco.json")):
            split_of[fr.orig] = sp
            frames[fr.orig] = fr
    missing = [n for n in frames if n not in v1]
    if missing:
        raise RuntimeError(f"{len(missing)} export frames have no v1 auto "
                           f"label, e.g. {missing[:3]}")

    if not args.dry_run:
        os.makedirs(OUT_DIR, exist_ok=True)

    rows, n_img, n_slivers = [], 0, 0
    for name in sorted(frames):
        fr = frames[name]
        h, w = fr.height, fr.width
        a_o, a_i = v1[name]
        m1 = fill(a_o, a_i, h, w)
        mf = fill(fr.outer, fr.inner, h, w)
        removed = ((m1 == 1) & (mf == 0)).astype(np.uint8)
        if not removed.any():
            continue

        nl, lab, stats, _ = cv2.connectedComponentsWithStats(removed, 8)
        keep = []
        for k in range(1, nl):
            x, y, bw, bh, area = (int(v) for v in stats[k])
            edge = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
            if area >= args.big_area or (edge and area >= args.edge_area):
                keep.append((k, x, y, bw, bh, area, edge))
            elif area >= 50:
                n_slivers += 1
        if not keep:
            continue

        m2 = fill(*v2[name], h, w)
        m3 = fill(*v3[name], h, w)
        m6 = fill(*v6[name], h, w) if name in v6 else np.zeros((h, w), np.uint8)
        fin_outer = np.zeros((h, w), np.uint8)
        if fr.outer:
            cv2.fillPoly(fin_outer, [np.round(p).astype(np.int32)
                                     for p in fr.outer], 1)

        boxes, stages = [], []
        for k, x, y, bw, bh, area, edge in keep:
            comp = (lab == k).astype(np.uint8)
            st = attribute(comp, m2, m3, m6, fin_outer)
            stages.append(st)
            hit = match_reason(reasons.get(name, []), area)
            if hit and hit["stage"] != st:
                # the recorded filter log and the mask differencing disagree;
                # trust the log, it is what the code actually did
                st = hit["stage"]
            pad = 24
            boxes.append((max(0, x - pad), max(0, y - pad),
                          min(w - 1, x + bw + pad), min(h - 1, y + bh + pad)))
            rows.append({"split": split_of[name], "filename": name,
                         "clip": fr.clip, "stage": st, "area_px": area,
                         "touches_edge": int(edge), "bbox_x": x, "bbox_y": y,
                         "bbox_w": bw, "bbox_h": bh,
                         "n_blobs_in_frame": len(keep),
                         "auto_px": int(m1.sum()), "final_px": int(mf.sum()),
                         "fill_ratio": hit.get("fill_ratio", "") if hit else "",
                         "thick_ratio": hit.get("thick_ratio", "") if hit else "",
                         "reason": hit.get("reason", "") if hit else "",
                         "image": ""})

        if args.dry_run:
            continue

        img = cv2.imread(frame_path(name))
        if img is None:
            raise FileNotFoundError(frame_path(name))
        panels = [img.copy(), overlay(img, m1), overlay(img, mf)]
        for p in panels:
            for b in boxes:
                dashed_rect(p, (b[0], b[1]), (b[2], b[3]))
        fig = triptych(panels,
                       ["Original", "Auto label (HSV v1)", "Final label (export)"],
                       args.panel)
        stem = os.path.splitext(name)[0]
        out = os.path.join(OUT_DIR, f"{split_of[name]}_{stem}.jpg")
        cv2.imwrite(out, fig, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for r in rows[-len(keep):]:
            r["image"] = os.path.relpath(out, ROOT)
        n_img += 1

    rows.sort(key=lambda r: -r["area_px"])
    with open(CSV_PATH, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    n_frames = len({r["filename"] for r in rows})
    print(f"{len(rows)} removed blobs in {n_frames} frames "
          f"({n_img} images written)")
    print(f"  dropped {n_slivers} sub-threshold blobs as rasterisation slivers")
    print(f"\n{'stage':18s} {'blobs':>6s} {'frames':>7s} {'edge':>5s} "
          f"{'median px':>10s} {'max px':>8s}")
    for st in sorted({r["stage"] for r in rows}):
        g = [r for r in rows if r["stage"] == st]
        a = sorted(r["area_px"] for r in g)
        print(f"{st:18s} {len(g):6d} {len({r['filename'] for r in g}):7d} "
              f"{sum(r['touches_edge'] for r in g):5d} "
              f"{a[len(a)//2]:10d} {a[-1]:8d}")
    print(f"\n{'split':8s} {'blobs':>6s} {'frames':>7s}")
    for sp in ("train", "valid"):
        g = [r for r in rows if r["split"] == sp]
        print(f"{sp:8s} {len(g):6d} {len({r['filename'] for r in g}):7d}")
    print(f"\ncsv:    {os.path.relpath(CSV_PATH, ROOT)}")
    if not args.dry_run:
        print(f"images: {os.path.relpath(OUT_DIR, ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
