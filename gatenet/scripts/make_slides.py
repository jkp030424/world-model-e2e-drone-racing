#!/usr/bin/env python
"""Two presentation figures. Read-only: touches no run, checkpoint or label file.

    python scripts/make_slides.py --what clips       # slides/clips.png
    python scripts/make_slides.py --what labeling    # slides/cand_*.png
    python scripts/make_slides.py --what all

clips.png    one representative frame per clip, in a row, mask overlaid.
labeling.png Original | Auto label | After review, for one frame a HUMAN fixed
             in Roboflow. Run --what labeling to write the candidates, then
             --what labeling --pick <frame> to commit one as labeling.png.

"Auto label" is the first prelabel pass -- data/labels.json plus the two
top-up chains, before filter_signs.py, filter_objects.py and exclude_frames.py
ran. It is the honest "what the heuristic produced" panel. "After review" is
the Roboflow export, i.e. what actually trained the net. Both are rasterised
the same way (outer filled, inner punched back out) so the only difference on
screen is the difference in the polygons.

The boxes on labeling.png are restricted to HAND edits, and distinguish an
object the reviewer deleted (red "False positive" -> grey "Removed") from a
polygon the reviewer merely dragged (grey "Redrawn" in both panels). That
distinction is the whole point: see the CANDIDATES comment.

Everything is drawn at the ORIGINAL 1640x1232 and downscaled once at the end,
so the thin rims survive; drawing on an already-small image loses them.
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
FRAMES = os.path.join(ROOT, "data", "frames")
EXPORT = os.path.join(ROOT, "data", "roboflow_export_v1")
LABELS_V1 = os.path.join(ROOT, "data", "labels.json")
OUT_DIR = os.path.join(ROOT, "slides")

# The gates are physically red, so a red mask tint is invisible on them -- the
# brief allows any clearly visible colour, and cyan is red's complement.
MASK = (255, 235, 0)         # BGR cyan, the mask tint
# labeling.png box legend. No orange anywhere: orange is what
# scripts/review_removed.py uses for "a blob a FILTER deleted", and those are
# the removals that turned out to contain real gates. Keeping the palettes
# disjoint stops a slide box being read as that kind of removal.
BOX_FP = (60, 60, 235)       # red,   Auto label panel: "False positive"
BOX_GONE = (85, 85, 85)      # grey,  After review panel, same box: "Removed"
                             #        dark, not mid: these frames have a white
                             #        floor and a white pillar in them and a
                             #        150-grey dashed line disappears into both
BOX_ADD = (60, 200, 60)      # green, After review panel: "Added"
WHITE = (255, 255, 255)
BLACK = (25, 25, 25)

ALPHA = 0.45
FONT = cv2.FONT_HERSHEY_DUPLEX

# --- clips.png ------------------------------------------------------------- #
# Chosen by eye from a contact sheet of the highest-gate-area frames of each
# clip. Every one was then viewed at 1300px to check for shoppers: this is mall
# footage and a recognisable face must not go on a slide. Rejected for people:
# bg_002140, blur_003230, add_track_014775, g23_005954, track_002698.
CLIPS = [
    ("bg",    "bg_002217.png",        "Background"),
    ("blur",  "blur_002410.png",      "Motion blur"),
    ("g23",   "g23_004570.png",       "Double gate"),
    ("g14",   "g14_006119.png",       "Close-up"),
    ("track", "add_track_012171.png", "Track run"),
]

# g23 is G2 (upper) stacked on G3 (lower), NOT two gates side by side. Picking
# by "2 closed holes" was wrong: when the camera is close the upper gate's top
# edge leaves the frame, so its polygon never closes and the frame scores 1
# hole even though the stack is exactly what you want to show. These three were
# found by eye over all 61 labelled g23 frames and checked at 1400 px for
# shoppers. Rejected for people: 009093, 004477, 006508, 006601, 006324,
# 008632, 009001, 008909 -- all of which show the stack just as well.
G23_CANDIDATES = [
    "g23_004570.png",   # upper gate closed, lower cut at the bottom; cleanest
    "g23_006693.png",   # upper gate's top edge cut off -> only 1 closed hole
    "g23_006416.png",   # both openings closed, slight camera tilt
]

# --- labeling.png ---------------------------------------------------------- #
# HAND EDITS ONLY. The earlier version of this list ranked frames by the size of
# the largest removed blob and was wrong twice over:
#
#   * it called track_003576's 47.6k px removal a "red ceiling banner". It is
#     the TOP BAR of the gate the camera is passing under -- a gate that got
#     deleted, not a false positive that got cleaned up. Every one of those
#     removals came from filter_signs.py, whose fill_ratio feature cannot tell a
#     straight gate bar from a straight sign (a straight bar IS its own convex
#     hull, so fill_ratio ~ 1.0 either way). 37 of the 60 recorded removals
#     touch the frame edge and all of those are suspect. See
#     scripts/review_removed.py and data/review_removed.csv.
#   * it claimed "only 24 frames", because auto_labels() read data/labels.json
#     alone and silently skipped every add_/addv_ frame. The real figure is 60
#     blobs in 52 frames across the three v1 chains.
#
# So a slide must not present a filter removal as a corrected false positive.
# The candidates below are restricted to edits a HUMAN made in Roboflow:
# stage=roboflow_manual removals, and gates present in the export but absent
# from the HSV prelabel. filtered_frames() lists the 87 frames a filter touched,
# and build_labeling() reports whether a candidate is one of them rather than
# refusing it outright -- add_track_008658 is on that list and is still the best
# frame in the set, for the reason given under CANDIDATES.
MANUAL_CSV = os.path.join(ROOT, "data", "review_removed.csv")
AUTO_CHAINS = ("labels.json", "labels_add_v1.json", "labels_addv_v1.json")
FILTER_CHAINS = AUTO_CHAINS + ("labels_v2.json", "labels_add_v2.json",
                               "labels_addv_v2.json")
ADD_MIN_AREA = 3000          # ignore rasterisation slivers along a shared rim

#
# What the search actually turned up, over all 545 export frames:
#
#   * a gate the reviewer ADDED that the HSV pass had missed: ZERO. Every
#     added component of 3000 px or more sits within 60 px of a polygon the
#     prelabel already had -- it is an extension, not a new gate. The 137
#     frames where the prelabel has no shape at all are the intentional nulls,
#     empty in the export too.
#   * removals made by hand (present after both filters, absent from the
#     export) of 1500 px or more: 8 blobs in 5 frames, and only ONE of them
#     (add_track_008658, 332 px clear of any final polygon) is a distinct
#     object rather than a dragged vertex -- see is_standalone().
#
# So there is exactly one frame in the set that shows "the heuristic labelled
# something that is not a gate and a human deleted it". It does also carry a
# filter removal, but that one is checked: a flat red panel at (72,450,202,374),
# fill_ratio 0.82, not touching the frame edge, nothing like the edge-cut bars.
# The other two are the redraw frames, kept as previews so the difference is
# visible rather than asserted.
CANDIDATES = [
    ("add_track_008658.png", "train"),   # the one real hand-deleted FP
    ("track_024155.png",     "valid"),   # redraw + extension
    ("addv_g23_009740.png",  "valid"),   # redraw + extension
]


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def frame_path(orig: str) -> str:
    """data/frames/<clip>/<orig>, with the sampling-stage prefix stripped."""
    stem = os.path.splitext(orig)[0]
    for p in ("addv_", "add_"):
        if stem.startswith(p):
            stem = stem[len(p):]
            break
    clip = stem.rsplit("_", 1)[0]
    return os.path.join(FRAMES, clip, orig)


def fill(polys_outer, polys_inner, h: int, w: int) -> np.ndarray:
    """outer union minus inner union, uint8 {0,1} at full resolution."""
    m = np.zeros((h, w), np.uint8)
    if polys_outer:
        cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in polys_outer], 1)
    if polys_inner:
        cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in polys_inner], 0)
    return m


def overlay(img: np.ndarray, mask: np.ndarray, colour=MASK,
            alpha: float = ALPHA, outline: int = 5) -> np.ndarray:
    out = img.copy()
    if mask.any():
        tint = np.zeros_like(img)
        tint[:] = colour
        sel = mask.astype(bool)
        out[sel] = cv2.addWeighted(img, 1 - alpha, tint, alpha, 0)[sel]
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, colour, outline)
    return out


def caption(width: int, height: int, text: str, scale: float,
            thick: int) -> np.ndarray:
    strip = np.full((height, width, 3), 255, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(strip, text, ((width - tw) // 2, (height + th) // 2),
                FONT, scale, BLACK, thick, cv2.LINE_AA)
    return strip


def row(panels: list[np.ndarray], labels: list[str], panel_w: int,
        gap: int, margin: int, cap_h: int, cap_scale: float,
        cap_thick: int) -> np.ndarray:
    tiles = []
    for p, lab in zip(panels, labels):
        h, w = p.shape[:2]
        ph = int(round(panel_w * h / w))
        small = cv2.resize(p, (panel_w, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(small, (0, 0), (panel_w - 1, ph - 1), (205, 205, 205), 1)
        tiles.append(np.vstack([small,
                                caption(panel_w, cap_h, lab, cap_scale,
                                        cap_thick)]))
    th = max(t.shape[0] for t in tiles)
    strip = np.full((th, 0, 3), 255, np.uint8)
    cells = []
    for i, t in enumerate(tiles):
        if i:
            cells.append(np.full((th, gap, 3), 255, np.uint8))
        pad = th - t.shape[0]
        if pad:
            t = np.vstack([t, np.full((pad, t.shape[1], 3), 255, np.uint8)])
        cells.append(t)
    strip = np.hstack(cells)
    return cv2.copyMakeBorder(strip, margin, margin, margin, margin,
                              cv2.BORDER_CONSTANT, value=WHITE)


# --------------------------------------------------------------------------- #
# clips.png
# --------------------------------------------------------------------------- #
def export_frames() -> dict:
    out = {}
    for sp in ("train", "valid"):
        for fr in load_coco(os.path.join(EXPORT, sp, "_annotations.coco.json")):
            out[fr.orig] = fr
    return out


def build_clips(panel_w: int, g23: str = "") -> np.ndarray:
    ex = export_frames()
    clips = [(c, (g23 or n) if c == "g23" else n, l) for c, n, l in CLIPS]
    panels, labels = [], []
    for clip, name, label in clips:
        img = cv2.imread(frame_path(name))
        if img is None:
            raise FileNotFoundError(frame_path(name))
        fr = ex[name]
        m = fill(fr.outer, fr.inner, img.shape[0], img.shape[1])
        panels.append(overlay(img, m))
        labels.append(label)
        print(f"  {clip:6s} {name:24s} mask {int(m.sum()):7d} px")
    return row(panels, labels, panel_w, gap=18, margin=18, cap_h=88,
               cap_scale=1.5, cap_thick=2)


# --------------------------------------------------------------------------- #
# labeling.png
# --------------------------------------------------------------------------- #
def auto_labels() -> dict:
    """The HSV prelabel -> {filename: (outer polys, inner polys)}.

    All THREE v1 chains, merged. Reading data/labels.json alone -- which this
    function used to do -- covers the base sampling only and silently returns
    nothing for the add_track_* and addv_* frames, which is where the hand
    edits that this figure is about actually live.
    """
    out = {}
    for fn in AUTO_CHAINS:
        path = os.path.join(ROOT, "data", fn)
        with open(path) as f:
            j = json.load(f)
        if "sign_filter" in j:
            raise RuntimeError(f"{path} already has the sign filter applied; "
                               "this figure needs the raw first pass")
        for rec in j["frames"]:
            o, i = [], []
            for s in rec["shapes"]:
                a = np.asarray(s["points"], np.float64).reshape(-1, 2)
                (o if s["cls"] == "gate_outer" else i).append(a)
            out[rec["filename"]] = (o, i)
    return out


def filtered_frames() -> set:
    """Frames where filter_signs/filter_objects dropped anything at all.

    Excluded from the candidate list wholesale, at any blob size: a filter
    removal cannot be presented as a corrected false positive because some of
    them are deleted gate bars (see the CANDIDATES comment).
    """
    out = set()
    for fn in FILTER_CHAINS:
        with open(os.path.join(ROOT, "data", fn)) as f:
            j = json.load(f)
        for rec in j["frames"]:
            if rec.get("removed_blobs") or rec.get("removed_objects"):
                out.add(rec["filename"])
    return out


def manual_boxes(name: str) -> list[tuple]:
    """(x, y, w, h, area) of the blobs a HUMAN deleted in Roboflow.

    Taken from data/review_removed.csv rather than re-differenced here, so the
    boxes on the slide are exactly the rows whose stage that script attributed
    -- two independent ways -- to roboflow_manual.
    """
    out = []
    with open(MANUAL_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["filename"] == name and r["stage"] == "roboflow_manual":
                out.append((int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]),
                            int(r["bbox_h"]), int(r["area_px"])))
    return sorted(out, key=lambda b: -b[4])


def is_standalone(box, m_final: np.ndarray, far: int = 60) -> bool:
    """Was a DISTINCT object deleted, or was a kept polygon just redrawn?

    This matters more than it looks. Four of the five by-hand removals in the
    whole export sit 1 px from a gate the export still carries: the reviewer
    dragged the polygon, and the leftover sliver is not a false positive. Only
    add_track_008658's blob is 332 px clear of anything final, i.e. an object
    that was labelled and then judged not to be a gate. Captioning a redraw
    "False positive" would be the same class of error as calling a deleted gate
    bar a ceiling banner, so the caption follows this test, not the stage.
    """
    if not m_final.any():
        return True
    x, y, bw, bh = box[:4]
    dist = cv2.distanceTransform((m_final == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dist[y:y + bh, x:x + bw].min()) > far


def boxes_of(diff: np.ndarray, min_area: int = ADD_MIN_AREA) -> list[tuple]:
    """Bounding boxes of the connected components of a difference mask."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(diff.astype(np.uint8), 8)
    out = []
    for s in stats[1:]:
        if s[4] >= min_area:
            out.append((int(s[0]), int(s[1]), int(s[2]), int(s[3]), int(s[4])))
    return sorted(out, key=lambda b: -b[4])


def dashed_rect(img: np.ndarray, p0, p1, colour, thick: int = 10,
                dash: int = 46) -> None:
    """Dashed rectangle, in place. Solid would read as part of the mask outline."""
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, dash * 2):
        xe = min(x + dash, x1)
        cv2.line(img, (x, y0), (xe, y0), colour, thick)
        cv2.line(img, (x, y1), (xe, y1), colour, thick)
    for y in range(y0, y1, dash * 2):
        ye = min(y + dash, y1)
        cv2.line(img, (x0, y), (x0, ye), colour, thick)
        cv2.line(img, (x1, y), (x1, ye), colour, thick)


def mark(img: np.ndarray, boxes, colour, text: str = "", pad: int = 26,
         thick: int = 10) -> np.ndarray:
    """Dashed box per blob, with `text` once, on the largest one.

    Sized for the slide, not for this image: the panel is drawn at 1640 px wide
    and lands on screen at ~900, so everything here is about 1.8x what it needs
    to look like at the end. The text is stroked white underneath because these
    frames have both a white floor and a near-black shopfront in them.
    """
    out = img.copy()
    h, w = out.shape[:2]
    for k, (x, y, bw, bh, _) in enumerate(boxes):
        p0 = (max(0, x - pad), max(0, y - pad))
        p1 = (min(w - 1, x + bw + pad), min(h - 1, y + bh + pad))
        dashed_rect(out, p0, p1, colour, thick)
        if text and k == 0:
            scale, tt = 3.0, 6
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, tt)
            tx = min(max(8, p0[0]), w - tw - 8)
            ty = p0[1] - 22 if p0[1] - 22 - th > 0 else min(h - 12,
                                                            p1[1] + th + 26)
            cv2.putText(out, text, (tx, ty), FONT, scale, WHITE, tt + 8,
                        cv2.LINE_AA)
            cv2.putText(out, text, (tx, ty), FONT, scale, colour, tt,
                        cv2.LINE_AA)
    return out


def build_labeling(name: str, split: str, panel_w: int) -> tuple:
    img = cv2.imread(frame_path(name))
    if img is None:
        raise FileNotFoundError(frame_path(name))
    h, w = img.shape[:2]

    auto = auto_labels()[name]
    fr = export_frames()[name]
    m_auto = fill(auto[0], auto[1], h, w)
    m_final = fill(fr.outer, fr.inner, h, w)

    removed = ((m_auto == 1) & (m_final == 0)).astype(np.uint8)
    added = ((m_final == 1) & (m_auto == 0)).astype(np.uint8)
    b_rm, b_add = manual_boxes(name), boxes_of(added)
    fp = [b for b in b_rm if is_standalone(b, m_final)]
    redraw = [b for b in b_rm if b not in fp]

    # The removal box goes on BOTH label panels at the same coordinates: on the
    # auto label where the blob is, on the review panel where it no longer is.
    p_auto = mark(mark(overlay(img, m_auto), fp, BOX_FP, "False positive"),
                  redraw, BOX_GONE, "Redrawn")
    p_final = mark(mark(mark(overlay(img, m_final), fp, BOX_GONE, "Removed"),
                        redraw, BOX_GONE, "Redrawn"),
                   b_add, BOX_ADD, "Added")

    fig = row([img, p_auto, p_final],
              ["Original", "Auto label (HSV)", "After review"],
              panel_w, gap=16, margin=16, cap_h=84, cap_scale=1.45,
              cap_thick=2)
    info = {"frame": name, "split": split, "clip": fr.clip,
            "removed_px": int(removed.sum()), "added_px": int(added.sum()),
            "false_positive_boxes": [list(b) for b in fp],
            "redrawn_boxes": [list(b) for b in redraw],
            "added_boxes": [list(b) for b in b_add],
            "has_filter_removal": name in filtered_frames()}
    return fig, info


def record(**sections) -> None:
    """Merge into slides/sources.json.

    Merge rather than overwrite: --what clips and --what labeling are run
    separately (the Double gate panel was re-picked on its own), and a plain
    write would silently blank whichever section this invocation did not build.
    """
    path = os.path.join(OUT_DIR, "sources.json")
    cur = {}
    if os.path.exists(path):
        with open(path) as f:
            cur = json.load(f)
    cur.update(sections)
    with open(path, "w") as f:
        json.dump(cur, f, indent=2)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", default="all",
                    choices=["all", "clips", "labeling", "g23"])
    ap.add_argument("--g23", default="",
                    help="frame for the Double gate panel of clips.png")
    ap.add_argument("--clip-panel", type=int, default=600)
    ap.add_argument("--label-panel", type=int, default=900)
    ap.add_argument("--pick", default="",
                    help="candidate frame to save as labeling.png "
                         "(default: the first in CANDIDATES)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.what == "g23":
        print("g23 Double gate candidates")
        ex = export_frames()
        panels, labels = [], []
        for i, name in enumerate(G23_CANDIDATES, 1):
            img = cv2.imread(frame_path(name))
            fr = ex[name]
            m = fill(fr.outer, fr.inner, img.shape[0], img.shape[1])
            o = overlay(img, m)
            panels.append(o)
            labels.append(f"{i}  {os.path.splitext(name)[0]}")
            p = os.path.join(OUT_DIR, f"g23cand{i}_{os.path.splitext(name)[0]}.png")
            cv2.imwrite(p, cv2.resize(o, (1100, int(1100 * img.shape[0] / img.shape[1])),
                                      interpolation=cv2.INTER_AREA))
            print(f"  {name:20s} outer {len(fr.outer)} inner {len(fr.inner)} "
                  f"(closed holes), mask {int(m.sum()):7d} px -> {p}")
        fig = row(panels, labels, 820, gap=16, margin=16, cap_h=78,
                  cap_scale=1.3, cap_thick=2)
        p = os.path.join(OUT_DIR, "g23_candidates.png")
        cv2.imwrite(p, fig)
        print(f"  -> {p}  {fig.shape[1]}x{fig.shape[0]}")
        return 0

    if args.what in ("all", "clips"):
        print("clips.png")
        fig = build_clips(args.clip_panel, args.g23)
        p = os.path.join(OUT_DIR, "clips.png")
        cv2.imwrite(p, fig)
        print(f"  -> {p}  {fig.shape[1]}x{fig.shape[0]}")
        record(clips=[{"clip": c,
                       "frame": (args.g23 or n) if c == "g23" else n,
                       "label": l} for c, n, l in CLIPS])

    if args.what in ("all", "labeling"):
        print("labeling candidates")
        infos = []
        for i, (name, split) in enumerate(CANDIDATES, 1):
            fig, info = build_labeling(name, split, args.label_panel)
            p = os.path.join(OUT_DIR, f"cand{i}_{os.path.splitext(name)[0]}.png")
            cv2.imwrite(p, fig)
            info["preview"] = p
            infos.append((name, fig, info))
            print(f"  {name:22s} {info['split']:5s} "
                  f"FP {len(info['false_positive_boxes'])}, "
                  f"redrawn {len(info['redrawn_boxes'])}, "
                  f"added {len(info['added_boxes'])}"
                  f"{'  [also has a filter removal]' * info['has_filter_removal']}"
                  f"\n{'':24s} -> {p}")
        if not args.pick:
            print("  nothing saved as labeling.png; re-run with --pick <frame>")
            record(labeling=[i for _, _, i in infos])
            return 0
        pick = args.pick
        for name, fig, _ in infos:
            if name == pick:
                p = os.path.join(OUT_DIR, "labeling.png")
                cv2.imwrite(p, fig)
                print(f"  picked {name} -> {p}  {fig.shape[1]}x{fig.shape[0]}")
                break
        else:
            raise SystemExit(f"--pick {pick} is not one of {CANDIDATES}")
        record(labeling=[i for _, _, i in infos], labeling_picked=pick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
