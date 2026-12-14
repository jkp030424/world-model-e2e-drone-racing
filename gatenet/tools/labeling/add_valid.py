"""Step 10a: top up the VALID split only. train is never read or written.

    python tools/labeling/add_valid.py --dry-run   # room per clip, no decode
    python tools/labeling/add_valid.py             # frames + labels_addv_v1.json

v5 left valid at 60 frames -- too thin to compare models, and g14 valid has no
gate_inner at all. This pulls extra frames out of each clip's v5 VALID window
(valid_from..hi, so the split_gap dead band is excluded by construction) until
each clip reaches its target.

TARGETS are per-clip FINAL valid counts, not additions: blur 10, g23 25,
g14 25, track 35, bg as much as the window allows. They sum to ~98. v6 was
actually built with --fill-room, which ignores the targets and takes
everything the spacing rule allows: ~36% of these candidates die in
exclude_frames.py, so stopping at the target BEFORE the pipeline lands well
under it afterwards. See PRELABEL_V6.md section 2.

Where the room is. Candidates must sit at least MIN_GAP seconds away from every
EXISTING valid frame of the same clip. The original sampling interval is
0.98..1.57 s, so the midpoint between two surviving neighbours is only ~0.5 s
away and is NOT eligible -- the usable room is almost entirely the holes that
v4 left when it dropped contaminated frames, plus the tail after the last
sample. Two consequences, both measured in PRELABEL_V6.md:

  * bg has 0.00 s of room (2.3 s window, 3 frames 1.0 s apart) -> 0 added.
  * the holes are where contamination lived, so the new frames are expected to
    be dropped by exclude_frames.py at a HIGHER rate than a random sample.

Selection is farthest-point: the candidate furthest from everything already
chosen wins, so the additions spread over the whole window instead of clumping
into the largest hole. For clips in --prefer-inner (g14) the candidates whose
HSV pre-label has a gate_inner are ordered FIRST -- still farthest-point among
themselves -- so near/closed gates cannot be crowded out by the spread rule.

Two gates then run on each pick, and the result is logged per candidate in
data/review_v6/addv_rejected.csv. A reject does not cost a frame: the walk
continues down the priority list.

  spacing   >= --min-new-gap seconds from every new frame already accepted.
            Defaults to --min-gap, so the requested 0.7 s is symmetric.
  phash     same Hamming threshold sample_frames.py used, against the two
            bracketing existing valid frames and every new frame so far.

The spacing gate is the load-bearing one. MEASURED on this data: with spacing
disabled, phash at Hamming >= 6 accepted frames 0.05 s apart (183 of 203
candidates passed). phash here only catches frozen video, not "almost the same
picture", so it cannot be the redundancy rule on its own.

Nothing is labelled here beyond the HSV pre-label. The frames then go through
filter_signs.py -> filter_objects.py -> exclude_frames.py with default
thresholds, the same three scripts v2/v3/v4/v5 used.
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
from build_v5 import LABELS_V5
from prelabel import label_frame

LABELS_ADDV_V1 = os.path.join(C.ROOT, "data", "labels_addv_v1.json")
REVIEW_V6 = os.path.join(C.ROOT, "data", "review_v6")
REJECTS_CSV = os.path.join(REVIEW_V6, "addv_rejected.csv")
PREFIX = "addv_"

# per-clip FINAL valid count we are aiming for (not the number added).
# bg is not a requested figure: it is set deliberately high so that whatever bg
# ends up with is decided by --min-gap against its 2.3 s window, i.e. "as much
# as the window allows", and is visible in the free_s column rather than
# hardcoded here.
TARGETS = {"bg": 8, "blur": 10, "g23": 25, "g14": 25, "track": 35}
MIN_GAP = 0.7        # seconds from any EXISTING valid frame of the same clip
GRID_FRAMES = 4      # candidate every 4 frames = 0.05 s at 80 fps


def free_regions(lo: float, hi: float, taken: list[float], gap: float
                 ) -> list[tuple[float, float]]:
    """[lo,hi] minus a +-gap band around every existing frame time."""
    out = [(lo, hi)]
    for t in taken:
        nxt = []
        for a, b in out:
            if b <= t - gap or a >= t + gap:
                nxt.append((a, b))
                continue
            if a < t - gap:
                nxt.append((a, t - gap))
            if b > t + gap:
                nxt.append((t + gap, b))
        out = nxt
    return out


def grid_candidates(regions: list[tuple[float, float]], fps: float,
                    step: int) -> list[int]:
    """Frame indices on a fixed grid, kept only where they land in a region."""
    out = []
    for a, b in regions:
        f0, f1 = int(np.ceil(a * fps)), int(np.floor(b * fps))
        first = f0 + (-f0) % step          # keep the grid aligned across regions
        out.extend(range(first, f1 + 1, step))
    return sorted(set(out))


def fps_order(times: list[float], anchors: list[float]) -> list[int]:
    """Farthest-point ordering: each step takes the loneliest candidate left."""
    n = len(times)
    dist = [min((abs(times[i] - a) for a in anchors), default=1e9)
            for i in range(n)]
    left, order = set(range(n)), []
    while left:
        k = max(left, key=lambda i: (dist[i], -times[i]))
        order.append(k)
        left.discard(k)
        for i in left:
            dist[i] = min(dist[i], abs(times[i] - times[k]))
    return order


def priority(cands: list[dict], anchors: list[float], prefer_inner: bool
             ) -> list[dict]:
    """Order candidates: (optionally inner-bearing first,) then spread."""
    if not prefer_inner:
        idx = fps_order([c["time_s"] for c in cands], anchors)
        for rank, i in enumerate(idx):
            cands[i]["pick_rank"] = rank
            cands[i]["picked_for"] = "spread"
        return [cands[i] for i in idx]

    inner = [c for c in cands if c["n_inner"]]
    rest = [c for c in cands if not c["n_inner"]]
    out = []
    for pool, tag in ((inner, "inner_first"), (rest, "spread")):
        if not pool:
            continue
        # the spread pool starts out knowing where the inner picks went, so the
        # two tiers together still cover the window
        seed = anchors + [c["time_s"] for c in out]
        for i in fps_order([c["time_s"] for c in pool], seed):
            pool[i]["picked_for"] = tag
            out.append(pool[i])
    for rank, c in enumerate(out):
        c["pick_rank"] = rank
    return out


def collect(clip: str, win: dict, existing: list[dict], args
            ) -> tuple[list[dict], list[tuple[float, float]], list[int]]:
    """Decode the candidate grid of one clip and HSV pre-label every frame."""
    fps = win["fps"]
    taken = [r["time_s"] for r in existing]
    regions = free_regions(win["valid_from"], win["hi"], taken, args.min_gap)
    want = grid_candidates(regions, fps, args.grid_frames)
    if args.dry_run or not want:
        return [], regions, want

    cfg = C.RedConfig.from_json(C.HSV_JSON)
    cap = cv2.VideoCapture(os.path.join(C.RAW_DIR, f"{clip}.mp4"))
    todo, out, idx = set(want), [], 0
    # sequential grab, never cap.set(): seeking is off by one frame on g14/g23,
    # and every other frame in this dataset was extracted by sequential decode
    while todo:
        if not cap.grab():
            break
        if idx in todo:
            todo.discard(idx)
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                shapes, mask_area, iou, eps = label_frame(frame, cfg,
                                                          args.min_iou)
                hh, ww = frame.shape[:2]
                out.append({
                    "clip": clip, "frame_index": idx,
                    "time_s": round(idx / fps, 4),
                    "width": ww, "height": hh, "mask_area": mask_area,
                    "poly_iou": round(iou, 5), "eps_px": eps,
                    "n_inner": sum(1 for s in shapes if s.cls == "gate_inner"),
                    "shapes": shapes, "phash": C.phash(frame), "frame": frame,
                })
        idx += 1
    cap.release()
    return out, regions, want


def accept(ordered: list[dict], need: int, ex_hash: dict[int, np.ndarray],
           existing_idx: list[int], hmin: int, new_gap: float
           ) -> tuple[list[dict], list[dict]]:
    """Walk the priority list, gating each pick. Rejects do not cost count.

    Two gates, and the SPACING one is the load-bearing one. Measured on this
    data, phash at Hamming >= 6 lets frames 0.05 s apart through, so it cannot
    be trusted as the "not almost the same picture" rule on its own -- it only
    catches frozen video. new_gap applies the requested 0.7 s to new-vs-new as
    well as new-vs-existing, which is what actually keeps the valid split from
    filling up with repeats of one moment.
    """
    keep, rejects, taken_hash = [], [], []
    for c in ordered:
        if len(keep) >= need:
            break
        near = [j for j in (max((e for e in existing_idx if e <= c["frame_index"]),
                                default=None),
                            min((e for e in existing_idx if e >= c["frame_index"]),
                                default=None)) if j in ex_hash]
        d_ex = min((C.hamming(c["phash"], ex_hash[j]) for j in near), default=99)
        d_new = min((C.hamming(c["phash"], h) for h in taken_hash), default=99)
        gap_new = min((abs(c["time_s"] - k["time_s"]) for k in keep), default=99.0)
        why = ("spacing" if gap_new < new_gap else
               "phash" if min(d_ex, d_new) < hmin else "")
        if why:
            rejects.append({"clip": c["clip"], "frame_index": c["frame_index"],
                            "time_s": c["time_s"], "gate": why,
                            "picked_for": c["picked_for"],
                            "pick_rank": c["pick_rank"],
                            "gap_to_new": round(gap_new, 3),
                            "hamming_to_existing": d_ex,
                            "hamming_to_new": d_new})
            continue
        keep.append(c)
        taken_hash.append(c["phash"])
    return keep, rejects


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V5)
    ap.add_argument("--targets", default="",
                    help="override as clip=n,clip=n (FINAL valid count)")
    ap.add_argument("--fill-room", action="store_true",
                    help="ignore the targets and take every frame the spacing "
                         "rule allows. Needed because exclude_frames.py drops "
                         "~40%% of these candidates (the eligible room IS the "
                         "contamination holes), so stopping at the target "
                         "pre-pipeline undershoots it post-pipeline")
    ap.add_argument("--prefer-inner", default="g14",
                    help="comma list of clips where gate_inner frames go first")
    ap.add_argument("--min-gap", type=float, default=MIN_GAP,
                    help="seconds from any EXISTING valid frame")
    ap.add_argument("--min-new-gap", type=float, default=None,
                    help="seconds between two NEW frames; defaults to "
                         "--min-gap so the 0.7s rule is symmetric")
    ap.add_argument("--grid-frames", type=int, default=GRID_FRAMES)
    ap.add_argument("--hamming-min", type=int, default=6,
                    help="same threshold sample_frames.py used")
    ap.add_argument("--min-iou", type=float, default=0.98)
    ap.add_argument("--png-level", type=int, default=3)
    ap.add_argument("--out", default=LABELS_ADDV_V1)
    ap.add_argument("--rejects", default=REJECTS_CSV)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = {c: 10 ** 6 for c in C.CLIP_SPEC} if args.fill_room else dict(TARGETS)
    for part in filter(None, args.targets.split(",")):
        k, v = part.split("=")
        targets[k.strip()] = int(v)
    prefer = {c.strip() for c in args.prefer_inner.split(",") if c.strip()}
    new_gap = args.min_gap if args.min_new_gap is None else args.min_new_gap

    with open(args.labels) as f:
        data = json.load(f)
    wins = data["trim"]["windows"]
    by_clip = {c: [] for c in C.CLIP_SPEC}
    for rec in data["frames"]:
        if rec["split"] == "valid":
            by_clip[rec["clip"]].append(rec)
    for v in by_clip.values():
        v.sort(key=lambda r: r["time_s"])

    cfg = C.RedConfig.from_json(C.HSV_JSON)
    records, rejects = [], []
    print(f"{'clip':6s} {'valid window':>16s} {'have':>5s} {'want':>5s} "
          f"{'need':>5s} {'free_s':>7s} {'reg':>4s} {'cand':>5s} {'kept':>5s}")
    for clip in C.CLIP_SPEC:
        win = wins[clip]
        have = by_clip[clip]
        need = max(0, min(targets.get(clip, 0), 999) - len(have))
        cands, regions, grid = collect(clip, win, have, args)
        free_s = sum(b - a for a, b in regions)
        kept = []
        if need and cands:
            ordered = priority(cands, [r["time_s"] for r in have],
                               clip in prefer)
            ex_hash = {}
            for r in have:
                img = cv2.imread(C.frame_path(clip, r["filename"]))
                if img is not None:
                    ex_hash[r["frame_index"]] = C.phash(img)
            kept, rej = accept(ordered, need, ex_hash,
                               [r["frame_index"] for r in have],
                               args.hamming_min, new_gap)
            rejects.extend(rej)
        print(f"{clip:6s} [{win['valid_from']:6.1f},{win['hi']:6.1f}] "
              f"{len(have):5d} {min(targets.get(clip, 0), 999):5d} {need:5d} "
              f"{free_s:7.2f} {len(regions):4d} "
              f"{len(grid) if not args.dry_run else len(grid):5d} "
              f"{len(kept):5d}")
        if args.dry_run:
            continue

        out_dir = os.path.join(C.FRAME_DIR, clip)
        os.makedirs(out_dir, exist_ok=True)
        for c in sorted(kept, key=lambda c: c["frame_index"]):
            fn = f"{PREFIX}{clip}_{c['frame_index']:06d}.png"
            cv2.imwrite(os.path.join(out_dir, fn), c["frame"],
                        [cv2.IMWRITE_PNG_COMPRESSION, args.png_level])
            records.append({
                "clip": clip, "filename": fn, "split": "valid",
                "frame_index": c["frame_index"], "width": c["width"],
                "height": c["height"], "mask_area": c["mask_area"],
                "poly_iou": c["poly_iou"], "eps_px": c["eps_px"],
                "red_detected": None, "time_s": c["time_s"],
                "sampled_at": c["picked_for"],
                "shapes": [{"cls": s.cls, "parent": s.parent,
                            "area": round(s.area, 1),
                            "points": np.round(s.points, 1).tolist()}
                           for s in c["shapes"]],
                "dropped_shapes": 0, "dropped_area": 0,
            })

    if args.dry_run:
        return

    os.makedirs(os.path.dirname(args.rejects), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"hsv": cfg.__dict__, "min_iou": args.min_iou,
                   "min_gap_s": args.min_gap, "min_new_gap_s": new_gap,
                   "targets": targets,
                   "prefer_inner": sorted(prefer), "frames": records}, f)
    with open(args.rejects, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "frame_index", "time_s",
                                          "gate", "picked_for", "pick_rank",
                                          "gap_to_new", "hamming_to_existing",
                                          "hamming_to_new"])
        w.writeheader()
        w.writerows(rejects)

    nsp = sum(1 for r in rejects if r["gate"] == "spacing")
    print(f"\nkept {len(records)}, rejected {len(rejects)} "
          f"({nsp} too close in time, {len(rejects) - nsp} phash duplicates)")
    for clip in C.CLIP_SPEC:
        rr = [r for r in records if r["clip"] == clip]
        if not rr:
            continue
        ts = sorted(r["time_s"] for r in rr)
        mg = min((b - a for a, b in zip(ts, ts[1:])), default=0.0)
        print(f"  {clip:6s} +{len(rr):3d}  inner_first "
              f"{sum(1 for r in rr if r['sampled_at'] == 'inner_first'):3d}  "
              f"with_inner {sum(1 for r in rr if any(s['cls'] == 'gate_inner' for s in r['shapes'])):3d}  "
              f"NULL {sum(1 for r in rr if not r['shapes']):3d}  "
              f"min gap between new {mg:.2f}s")
    ious = np.array([r["poly_iou"] for r in records]) if records else np.zeros(1)
    print(f"  poly IoU min {ious.min():.4f} mean {ious.mean():.4f}")
    print(f"-> {args.out}\n-> {args.rejects}")


if __name__ == "__main__":
    main()
