"""Step 7: build data/fix_list_v3.csv -- the human correction queue, in order.

    python tools/labeling/fix_list.py

One row per frame, sorted so that working top-down is the right order:

  priority 1  frames the user reviewed by hand and confirmed are wrong.
              These are NOT auto-corrected -- a human decides what happens.
  priority 2  the rest of the valid split. Valid is what every number in the
              report is measured against, so a bad label here is worse than a
              bad label in train.
  priority 3  train frames that look risky from the features alone: a big
              high-fill red region that matches the shopping-mall wall profile
              v2 deliberately let through, or a gate_outer covering a large
              share of the frame (a near/cut-off gate, the case the polygon
              pipeline is weakest on).

Everything not listed is believed fine and is not worth a human's time.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C
from filter_objects import LABELS_V3, blobs_with_aspect
from filter_signs import load_frames

FIX_CSV = os.path.join(C.ROOT, "data", "fix_list_v3.csv")
FIELDS = ["priority", "split", "clip", "filename", "reason", "detail",
          "n_outer", "n_inner", "max_area_frac"]

# confirmed wrong by the user's own review of the valid sheets
CONFIRMED = """
blur_004153 blur_004666 blur_004768 blur_004871
g14_008174 g14_008455 g14_008828 g14_008922 g14_009015
g23_009555 g23_009739 g23_010201 g23_010293 g23_010386
g23_010478 g23_010570 g23_010663 g23_010847
track_021143 track_022273
""".split()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V3)
    ap.add_argument("--out", default=FIX_CSV)
    ap.add_argument("--wall-area", type=float, default=50000.0)
    ap.add_argument("--wall-fill", type=float, default=0.80)
    ap.add_argument("--big-frac", type=float, default=0.10)
    args = ap.parse_args()

    data = load_frames(args.labels)
    confirmed = set(CONFIRMED)
    order = {c: i for i, c in enumerate(C.CLIP_SPEC)}
    rows = []

    for rec in data["frames"]:
        stem = rec["filename"][:-4]
        blobs = blobs_with_aspect(rec)
        frame_area = rec["width"] * rec["height"]
        max_frac = max((b["area"] / frame_area for b in blobs), default=0.0)
        n_out = sum(1 for s in rec["shapes"] if s["cls"] == "gate_outer")
        n_in = sum(1 for s in rec["shapes"] if s["cls"] == "gate_inner")

        if stem in confirmed:
            pri, reason = 1, "user_confirmed_error"
            detail = "flagged by hand during valid review; not auto-corrected"
        elif rec["split"] == "valid":
            pri, reason = 2, "valid_split"
            detail = ("valid frame; every reported metric is measured on these"
                      if rec["shapes"] else
                      "valid frame, NULL image -- check no gate was missed")
        else:
            why = []
            walls = [b for b in blobs if not b["has_inner"]
                     and b["fill_ratio"] >= args.wall_fill
                     and b["area"] >= args.wall_area]
            if walls:
                big = max(walls, key=lambda b: b["area"])
                why.append(f"suspect_wall(area={big['area']:.0f},"
                           f"fill={big['fill_ratio']:.2f})")
            if max_frac >= args.big_frac:
                why.append(f"large_outer({max_frac:.1%} of frame)")
            if not why:
                continue
            pri, reason = 3, "+".join(w.split("(")[0] for w in why)
            detail = "; ".join(why)

        rows.append({"priority": pri, "split": rec["split"], "clip": rec["clip"],
                     "filename": rec["filename"], "reason": reason,
                     "detail": detail, "n_outer": n_out, "n_inner": n_in,
                     "max_area_frac": round(max_frac, 4)})

    rows.sort(key=lambda r: (r["priority"], order[r["clip"]],
                             int(r["filename"].rsplit("_", 1)[1][:-4])))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} rows -> {args.out}")
    for p in (1, 2, 3):
        sel = [r for r in rows if r["priority"] == p]
        per = {}
        for r in sel:
            per[r["reason"]] = per.get(r["reason"], 0) + 1
        print(f"  priority {p}: {len(sel):4d}  "
              + "  ".join(f"{k}={v}" for k, v in sorted(per.items())))


if __name__ == "__main__":
    main()
