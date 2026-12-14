"""Step 10: merge the valid top-up into v5. train is copied through untouched.

    python tools/labeling/build_v6.py --dry-run     # counts only
    python tools/labeling/build_v6.py               # labels_v6.json + excluded_v6.csv

v6 differs from v5 in exactly one way: valid has more frames in it. No window,
no boundary, no threshold and no train frame changes. The script asserts that
-- if a single train record differs from v5 it refuses to write.

The added frames arrive already filtered (add_valid.py -> filter_signs.py ->
filter_objects.py -> exclude_frames.py, the same four steps and the same
default thresholds as every other frame in the set), so all that happens here
is a window check and an append.

MANUAL_DROP is the one place a human judgement enters v6. exclude_frames.py is
frame-level GEOMETRY: it drops a red blob that has a hole but fills its hull
(wall fused to a gate), or one that is big, hole-less and solid. An L-shaped
slice of a red wall has no hole AND a low fill ratio, so it passes both tests.
data/review_v6/zoom_g14_borderline.jpg shows one: addv_g14_007464 labels the
BURGERRY wall corner as a gate. In train that would be one bad sample; in
valid it would mean the score rewards firing on red walls, which is the exact
failure v4 was built to stop. Use --keep-reviewed to put it back.

excluded_v6.csv carries the whole v5 ledger forward and adds the addv rows, so
one file still answers "why is this frame not in the set" for every frame ever
sampled. The v5 column `split_v4` is renamed `split` -- it always meant "the
split this frame had before this stage removed it".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C

LABELS_V5 = os.path.join(C.ROOT, "data", "labels_v5.json")
LABELS_ADDV = os.path.join(C.ROOT, "data", "labels_addv_v4.json")
EXCLUDED_V5 = os.path.join(C.ROOT, "data", "excluded_v5.csv")
EXCLUDED_ADDV = os.path.join(C.ROOT, "data", "excluded_addv.csv")
LABELS_V6 = os.path.join(C.ROOT, "data", "labels_v6.json")
EXCLUDED_CSV = os.path.join(C.ROOT, "data", "excluded_v6.csv")

FIELDS = ["stage", "split", "clip", "filename", "reason", "detail",
          "time_s", "n_outer", "n_inner"]

# inspected by eye in data/review_v6/ -- see the module docstring
MANUAL_DROP = {
    "addv_g14_007464.png":
        "red BURGERRY wall corner labelled as gate_outer; L-shaped so it has "
        "no hole (wall_fused_gate misses it) and a low fill ratio "
        "(solid_red_block misses it). Confirmed in "
        "data/review_v6/zoom_g14_borderline.jpg",
}


def carried(path: str, stage: str, split_key: str) -> list[dict]:
    """Older exclusion ledgers, re-shaped into the v6 columns."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append({"stage": r.get("stage", stage),
                        "split": r.get(split_key, ""), "clip": r["clip"],
                        "filename": r["filename"], "reason": r["reason"],
                        "detail": r.get("detail", ""),
                        "time_s": r.get("time_s", ""),
                        "n_outer": r.get("n_outer", ""),
                        "n_inner": r.get("n_inner", "")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V5)
    ap.add_argument("--add", default=LABELS_ADDV)
    ap.add_argument("--out", default=LABELS_V6)
    ap.add_argument("--excluded", default=EXCLUDED_CSV)
    ap.add_argument("--keep-reviewed", action="store_true",
                    help="skip MANUAL_DROP, i.e. trust the geometry rules alone")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.labels) as f:
        data = json.load(f)
    with open(args.add) as f:
        add = json.load(f)
    wins = data["trim"]["windows"]

    base = data["frames"]
    n_train_before = sum(1 for r in base if r["split"] == "train")
    rows = carried(EXCLUDED_V5, "v5", "split_v4")

    kept_add, dropped = [], []
    for rec in add["frames"]:
        w = wins[rec["clip"]]
        if rec["split"] != "valid":
            raise RuntimeError(f"{rec['filename']}: split={rec['split']}, "
                               f"add_valid.py must only produce valid frames")
        if not (w["valid_from"] <= rec["time_s"] <= w["hi"]):
            raise RuntimeError(f"{rec['filename']}: t={rec['time_s']} outside "
                               f"the valid window "
                               f"[{w['valid_from']:.1f},{w['hi']:.1f}]")
        why = MANUAL_DROP.get(rec["filename"])
        if why and not args.keep_reviewed:
            dropped.append(rec)
            rows.append({"stage": "v6", "split": "valid", "clip": rec["clip"],
                         "filename": rec["filename"],
                         "reason": "reviewer_confirmed_error", "detail": why,
                         "time_s": round(rec["time_s"], 2),
                         "n_outer": sum(1 for s in rec["shapes"]
                                        if s["cls"] == "gate_outer"),
                         "n_inner": sum(1 for s in rec["shapes"]
                                        if s["cls"] == "gate_inner")})
            continue
        kept_add.append(rec)

    rows += carried(EXCLUDED_ADDV, "addv", "split")
    kept = base + kept_add
    if sum(1 for r in kept if r["split"] == "train") != n_train_before:
        raise RuntimeError("train changed; v6 must only touch valid")

    order = {c: i for i, c in enumerate(C.CLIP_SPEC)}
    kept.sort(key=lambda r: (order[r["clip"]], r["frame_index"], r["filename"]))
    rows.sort(key=lambda r: (r["stage"], order.get(r["clip"], 9), r["filename"]))

    print(f"{'clip':6s} {'train':>6s} {'valid v5':>9s} {'+new':>5s} "
          f"{'-review':>8s} {'valid v6':>9s} {'lab':>5s} {'null':>5s} "
          f"{'inner_f':>8s}")
    tot = [0] * 7
    for c in C.CLIP_SPEC:
        tr = sum(1 for r in kept if r["clip"] == c and r["split"] == "train")
        v5 = sum(1 for r in base if r["clip"] == c and r["split"] == "valid")
        nw = sum(1 for r in kept_add if r["clip"] == c)
        dr = sum(1 for r in dropped if r["clip"] == c)
        vv = [r for r in kept if r["clip"] == c and r["split"] == "valid"]
        lab = sum(1 for r in vv if r["shapes"])
        inf = sum(1 for r in vv
                  if any(s["cls"] == "gate_inner" for s in r["shapes"]))
        print(f"{c:6s} {tr:6d} {v5:9d} {nw:5d} {dr:8d} {len(vv):9d} "
              f"{lab:5d} {len(vv) - lab:5d} {inf:8d}")
        for i, v in enumerate((tr, v5, nw, dr, len(vv), lab, len(vv) - lab)):
            tot[i] += v
    print(f"{'TOTAL':6s} {tot[0]:6d} {tot[1]:9d} {tot[2]:5d} {tot[3]:8d} "
          f"{tot[4]:9d} {tot[5]:5d} {tot[6]:5d}")

    if args.dry_run:
        return

    data["frames"] = kept
    data["valid_topup"] = {"min_gap_s": add.get("min_gap_s"),
                           "min_new_gap_s": add.get("min_new_gap_s"),
                           "targets": add.get("targets"),
                           "prefer_inner": add.get("prefer_inner"),
                           "added": len(kept_add),
                           "manual_drop": sorted(MANUAL_DROP)
                           if not args.keep_reviewed else []}
    with open(args.out, "w") as f:
        json.dump(data, f)
    with open(args.excluded, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(kept)} frames -> {args.out}")
    print(f"{len(rows)} exclusions -> {args.excluded}")
    per: dict[tuple[str, str], int] = {}
    for r in rows:
        per[(r["stage"], r["reason"])] = per.get((r["stage"], r["reason"]), 0) + 1
    for (stage, reason), n in sorted(per.items()):
        print(f"  {stage:4s} {reason:28s} {n:4d}")


if __name__ == "__main__":
    main()
