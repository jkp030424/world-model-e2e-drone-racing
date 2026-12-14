"""Step 8: drop CONTAMINATED FRAMES instead of trying to repair their labels.

    python tools/labeling/exclude_frames.py --stats     # candidate listing
    python tools/labeling/exclude_frames.py --montage   # overlays to look at
    python tools/labeling/exclude_frames.py             # write labels_v4.json

v2 removed red signage blobs, v3 removed small red objects. Both had to KEEP
when unsure, because a wrongly deleted blob is a silently missing label. This
step inverts that bias: the output is a frame list, so when a frame looks wrong
it simply leaves the dataset. A dropped frame costs one training sample; a kept
bad frame teaches the model that a shop wall is a gate.

Two sources of exclusion:

  manual   frames the user reviewed by hand and confirmed are wrong. Dropped
           unconditionally, whatever the geometry says.
  auto     frames whose geometry shows the same contamination:

    wall_fused_gate   a blob that HAS a hole -- so it really is a gate -- but
                      whose fill_ratio is far above what a bare gate can reach.
                      A gate is a 15 cm band: rasterised against its own convex
                      hull it lands at 0.28..0.35 (measured p5..p75 over all 199
                      blobs with a hole in v3). Extra solid red fused to the
                      frame is the only way that number climbs. This is the
                      "버거리 벽이 게이트에 붙은" case.
    solid_red_block   a blob with NO hole that is both large and hull-filling.
                      v2 deliberately let these through because a close-up gate
                      bar cut by the frame edge scores the same; now they go.

bg is all-negative background footage with no red at all, and its NULL frames
are the cleanest negatives in the set, so they are never auto-excluded.

Thresholds are not from a distribution alone -- the overlays in
data/review_v4/candidates/ were inspected before fixing them. See THRESHOLDS
below for what was seen.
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
from filter_objects import blobs_with_aspect
from filter_signs import load_frames, overlay
from fix_list import CONFIRMED

LABELS_V3 = os.path.join(C.ROOT, "data", "labels_v3.json")
LABELS_V4 = os.path.join(C.ROOT, "data", "labels_v4.json")
REVIEW_V4 = os.path.join(C.ROOT, "data", "review_v4")
EXCLUDED_CSV = os.path.join(C.ROOT, "data", "excluded_v4.csv")

FIELDS = ["split", "clip", "filename", "source", "reason", "detail",
          "n_outer", "n_inner", "max_area", "max_fill", "max_area_frac"]

# THRESHOLDS -- read off the overlays, see the module docstring.
#   hole_fill   0.45  bare gates with a hole sit at 0.28..0.35 (p75 = 0.349);
#                     the next value up the sorted list is 0.57, so 0.45 falls
#                     in an empty gap and still catches every fused case.
#   block_area  25000 ~1.2% of the 1640x1232 frame. Smaller red blocks are the
#                     posters and extinguishers v3 already handled.
#   block_fill  0.65  below this the blob is band-shaped inside its hull, i.e.
#                     gate-like, even when it is big.
HOLE_FILL = 0.45
BLOCK_AREA = 25000.0
BLOCK_FILL = 0.65


def frame_reasons(rec: dict, blobs: list[dict], hole_fill: float,
                  block_area: float, block_fill: float,
                  ghost: bool = False) -> list[tuple[str, str]]:
    """Geometric verdict for one frame: [] means the frame looks clean."""
    out = []
    if ghost:
        # the slab v2 deleted is still IN the picture, only unlabelled
        for r in rec.get("removed_blobs", []):
            if r["area"] >= block_area and r["fill_ratio"] >= block_fill:
                out.append(("ghost_slab",
                            f"v2 deleted a slab here (area={r['area']:.0f}, "
                            f"fill_ratio={r['fill_ratio']:.2f}); the red wall "
                            f"is still in the image"))
    for b in blobs:
        if b["has_inner"]:
            if b["fill_ratio"] >= hole_fill:
                out.append(("wall_fused_gate",
                            f"gate with hole but fill_ratio="
                            f"{b['fill_ratio']:.2f}>={hole_fill} "
                            f"(bare gate 0.28-0.35), area={b['area']:.0f}"))
        elif b["area"] >= block_area and b["fill_ratio"] >= block_fill:
            out.append(("solid_red_block",
                        f"no hole, area={b['area']:.0f}>={block_area:.0f}, "
                        f"fill_ratio={b['fill_ratio']:.2f}>={block_fill}"
                        + (", cut by frame edge" if b["touches_border"] else
                           ", fully inside frame")))
    return out


def judge(data: dict, args) -> list[dict]:
    """One record per frame: {rec, blobs, source, reason, detail}."""
    manual = set(CONFIRMED)
    out = []
    for rec in data["frames"]:
        blobs = blobs_with_aspect(rec)
        stem = rec["filename"][:-4]
        if stem in manual:
            src, pairs = "manual", [("user_confirmed_error",
                                     "flagged by hand during valid review")]
        elif rec["clip"] == "bg" and not rec["shapes"]:
            src, pairs = "", []          # cleanest negatives in the set; keep
        else:
            pairs = frame_reasons(rec, blobs, args.hole_fill, args.block_area,
                                  args.block_fill, args.drop_ghost_slabs)
            src = "auto" if pairs else ""
        out.append({"rec": rec, "blobs": blobs, "source": src,
                    "reason": "+".join(sorted({r for r, _ in pairs})),
                    "detail": "; ".join(d for _, d in pairs)})
    return out


def row_of(v: dict) -> dict:
    rec, blobs = v["rec"], v["blobs"]
    frame_area = rec["width"] * rec["height"]
    return {
        "split": rec["split"], "clip": rec["clip"], "filename": rec["filename"],
        "source": v["source"], "reason": v["reason"], "detail": v["detail"],
        "n_outer": sum(1 for s in rec["shapes"] if s["cls"] == "gate_outer"),
        "n_inner": sum(1 for s in rec["shapes"] if s["cls"] == "gate_inner"),
        "max_area": round(max((b["area"] for b in blobs), default=0.0), 1),
        "max_fill": round(max((b["fill_ratio"] for b in blobs), default=0.0), 4),
        "max_area_frac": round(max((b["area"] / frame_area for b in blobs),
                                   default=0.0), 4),
    }


# --------------------------------------------------------------------------- #
def cmd_stats(verdicts: list[dict], args) -> None:
    drop = [v for v in verdicts if v["source"]]
    print(f"{len(drop)} of {len(verdicts)} frames would be excluded\n")
    per_reason: dict[str, int] = {}
    for v in drop:
        key = f"{v['source']}:{v['reason']}"
        per_reason[key] = per_reason.get(key, 0) + 1
    for k, n in sorted(per_reason.items()):
        print(f"  {k:40s} {n:4d}")
    print()
    print(f"{'clip':6s} {'split':6s} {'before':>7s} {'drop':>5s} {'after':>6s}")
    for clip in C.CLIP_SPEC:
        for sp in ("train", "valid"):
            sel = [v for v in verdicts
                   if v["rec"]["clip"] == clip and v["rec"]["split"] == sp]
            if not sel:
                continue
            d = sum(1 for v in sel if v["source"])
            print(f"{clip:6s} {sp:6s} {len(sel):7d} {d:5d} {len(sel) - d:6d}")
    print("\nleast obvious auto drops (these decide the cut):")
    auto = [v for v in drop if v["source"] == "auto"]
    auto.sort(key=lambda v: max((b["fill_ratio"] for b in v["blobs"]), default=0))
    for v in auto[:12]:
        print(f"  {v['rec']['filename'][:-4]:18s} {v['rec']['split']:5s} "
              f"{v['detail']}")


def cmd_montage(verdicts: list[dict], args) -> None:
    out_dir = os.path.join(REVIEW_V4, "candidates")
    os.makedirs(out_dir, exist_ok=True)
    drop = [v for v in verdicts if v["source"] == "auto"]
    # sort so that the least obvious cases come first -- those decide the cut
    drop.sort(key=lambda v: max((b["fill_ratio"] for b in v["blobs"]), default=0))
    n = 0
    for v in drop[:args.n]:
        rec = v["rec"]
        img = cv2.imread(C.frame_path(rec["clip"], rec["filename"]))
        pairs = frame_reasons(rec, v["blobs"], args.hole_fill, args.block_area,
                              args.block_fill)
        bad = {d.split("area=")[0] for _, d in pairs}        # noqa: F841
        keep, bad_shapes = [], []
        for b in v["blobs"]:
            pts = np.asarray(rec["shapes"][b["shape_index"]]["points"], np.float32)
            lab = (f"f{b['fill_ratio']:.2f} a{b['area']:.0f}"
                   + (" +hole" if b["has_inner"] else ""))
            hit = (b["has_inner"] and b["fill_ratio"] >= args.hole_fill) or (
                not b["has_inner"] and b["area"] >= args.block_area
                and b["fill_ratio"] >= args.block_fill)
            (bad_shapes if hit else keep).append((pts, lab))
        vis = overlay(img, keep, bad_shapes, args.scale)
        cv2.putText(vis, f"{rec['filename'][:-4]} {rec['split']} {v['reason']}",
                    (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        cv2.imwrite(os.path.join(out_dir, f"{rec['filename'][:-4]}.jpg"), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        n += 1
    print(f"{n} of {len(drop)} auto candidates -> {out_dir}")


def cmd_apply(data: dict, verdicts: list[dict], args) -> None:
    rows = [row_of(v) for v in verdicts if v["source"]]
    order = {c: i for i, c in enumerate(C.CLIP_SPEC)}
    rows.sort(key=lambda r: (0 if r["source"] == "manual" else 1,
                             order[r["clip"]],
                             int(r["filename"].rsplit("_", 1)[1][:-4])))
    with open(args.excluded, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    dropped = {v["rec"]["filename"] for v in verdicts if v["source"]}
    data["frames"] = [v["rec"] for v in verdicts if not v["source"]]
    data["frame_filter"] = {"hole_fill": args.hole_fill,
                            "block_area": args.block_area,
                            "block_fill": args.block_fill,
                            "manual": sorted(CONFIRMED),
                            "bg_null_kept": True,
                            "n_excluded": len(dropped)}
    with open(args.out, "w") as f:
        json.dump(data, f)

    print(f"{len(rows)} frames excluded -> {args.excluded}")
    per_reason: dict[str, int] = {}
    for r in rows:
        per_reason[f"{r['source']}:{r['reason']}"] = per_reason.get(
            f"{r['source']}:{r['reason']}", 0) + 1
    for k, n in sorted(per_reason.items()):
        print(f"  {k:42s} {n:4d}")

    print(f"\n{'clip':6s} {'split':6s} {'before':>7s} {'drop':>5s} {'after':>6s}"
          f" {'outer':>6s} {'inner':>6s} {'NULL':>5s}")
    tot = [0, 0, 0, 0, 0, 0]
    for clip in C.CLIP_SPEC:
        for sp in ("train", "valid"):
            sel = [v for v in verdicts
                   if v["rec"]["clip"] == clip and v["rec"]["split"] == sp]
            if not sel:
                continue
            kept = [v["rec"] for v in sel if not v["source"]]
            d = len(sel) - len(kept)
            o = sum(1 for r in kept for s in r["shapes"] if s["cls"] == "gate_outer")
            i = sum(1 for r in kept for s in r["shapes"] if s["cls"] == "gate_inner")
            nl = sum(1 for r in kept if not r["shapes"])
            print(f"{clip:6s} {sp:6s} {len(sel):7d} {d:5d} {len(kept):6d} "
                  f"{o:6d} {i:6d} {nl:5d}")
            for k, add in enumerate((len(sel), d, len(kept), o, i, nl)):
                tot[k] += add
    print(f"{'TOTAL':13s} {tot[0]:7d} {tot[1]:5d} {tot[2]:6d} "
          f"{tot[3]:6d} {tot[4]:6d} {tot[5]:5d}")
    print(f"\n{len(data['frames'])} frames -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V3)
    ap.add_argument("--out", default=LABELS_V4)
    ap.add_argument("--excluded", default=EXCLUDED_CSV)
    ap.add_argument("--hole-fill", type=float, default=HOLE_FILL)
    ap.add_argument("--block-area", type=float, default=BLOCK_AREA)
    ap.add_argument("--block-fill", type=float, default=BLOCK_FILL)
    ap.add_argument("--drop-ghost-slabs", action="store_true",
                    help="also drop frames where v2 deleted a big slab: the "
                         "wall is still in the picture, only unlabelled. OFF "
                         "by default -- all 7 such frames were inspected "
                         "(data/review_v4/sheet_ghost.jpg) and their surviving "
                         "gate labels are visibly correct")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--scale", type=float, default=0.42)
    args = ap.parse_args()

    data = load_frames(args.labels)
    verdicts = judge(data, args)
    if args.stats:
        cmd_stats(verdicts, args)
        return
    if args.montage:
        cmd_montage(verdicts, args)
        return
    cmd_apply(data, verdicts, args)


if __name__ == "__main__":
    main()
