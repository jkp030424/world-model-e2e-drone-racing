"""Step 9: trim the clip ends, redraw the train/valid line, merge the extra
track frames.

    python tools/labeling/build_v5.py --dry-run     # counts only
    python tools/labeling/build_v5.py               # labels_v5.json + excluded_v5.csv

Three changes on top of v4, all of them about WHICH frames exist rather than
about the labels on them:

  trim        the first and last TRIM seconds of every clip are the operator
              walking in and out with the camera running. Nothing there is
              flying footage, so it cannot teach anything useful and it is
              over-represented in the tail (which is where valid lives).

  re-split    80/20 is now measured on the TRIMMED span, not the raw clip.
              Cutting 10 s off the end moves the boundary earlier, so some
              frames legitimately change side.

  split_gap   GAP seconds centred on the new boundary belong to neither split.
              At 80 fps the frames either side of the line are the same picture
              from the same few metres of corridor; without the gap the valid
              score measures memorisation, not generalisation. The gap is
              centred (GAP/2 each way) so neither split is favoured.

The extra track frames come in already filtered -- add_track.py runs them
through the identical v2/v3/v4 scripts -- so all this file does with them is
check they are inside the new train window and append them.

excluded_v5.csv is the full accounting for every frame ever sampled, carrying
the v4 reasons forward so one file answers "why is this frame not in the set".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C

LABELS_V4 = os.path.join(C.ROOT, "data", "labels_v4.json")
LABELS_ADD = os.path.join(C.ROOT, "data", "labels_add_v4.json")
EXCLUDED_V4 = os.path.join(C.ROOT, "data", "excluded_v4.csv")
EXCLUDED_ADD = os.path.join(C.ROOT, "data", "excluded_add.csv")
LABELS_V5 = os.path.join(C.ROOT, "data", "labels_v5.json")
EXCLUDED_CSV = os.path.join(C.ROOT, "data", "excluded_v5.csv")

TRIM_S = 10.0        # cut from BOTH ends of every clip
GAP_S = 3.0          # dead band straddling the train/valid boundary

FIELDS = ["stage", "split_v4", "clip", "filename", "reason", "detail",
          "time_s", "n_outer", "n_inner"]


def clip_window(clip: str, trim_s: float = TRIM_S, gap_s: float = GAP_S
                ) -> dict:
    """Usable span of one clip and where the split line falls inside it."""
    info = C.probe(os.path.join(C.RAW_DIR, f"{clip}.mp4"))
    lo = trim_s
    hi = info["seconds"] - trim_s
    if hi <= lo:
        raise RuntimeError(f"{clip}: {info['seconds']:.1f}s is shorter than "
                           f"2 x {trim_s}s of trim")
    boundary = lo + (1.0 - C.VALID_TAIL_FRACTION) * (hi - lo)
    return {"clip": clip, "seconds": info["seconds"], "fps": info["fps"],
            "lo": lo, "hi": hi, "boundary": boundary,
            "train_end": boundary - gap_s / 2.0,
            "valid_from": boundary + gap_s / 2.0}


def place(t: float, win: dict) -> tuple[str, str]:
    """(split, reason) for a frame at time t. split == "" means excluded."""
    if t < win["lo"]:
        return "", f"first {win['lo']:.0f}s of the clip (walk-in), t={t:.1f}s"
    if t > win["hi"]:
        return "", (f"last {win['seconds'] - win['hi']:.0f}s of the clip "
                    f"(walk-out), t={t:.1f}s")
    if win["train_end"] <= t <= win["valid_from"]:
        return "", (f"inside the {win['valid_from'] - win['train_end']:.0f}s "
                    f"dead band at the split boundary "
                    f"({win['train_end']:.1f}..{win['valid_from']:.1f}s), "
                    f"t={t:.1f}s")
    return ("train" if t < win["train_end"] else "valid"), ""


def time_of(rec: dict, idx: dict, fps: float) -> float:
    """Frame time in seconds. index.csv when known, else frame_index / fps."""
    row = idx.get(rec["filename"])
    if row is not None:
        return float(row["time_s"])
    return rec["frame_index"] / fps if fps else 0.0


def carried_rows(path: str, stage: str) -> list[dict]:
    """v4 / add exclusions, re-shaped into the v5 ledger."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append({"stage": stage, "split_v4": r.get("split", ""),
                        "clip": r["clip"], "filename": r["filename"],
                        "reason": r["reason"], "detail": r.get("detail", ""),
                        "time_s": r.get("time_s", ""),
                        "n_outer": r.get("n_outer", ""),
                        "n_inner": r.get("n_inner", "")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_V4)
    ap.add_argument("--add", default=LABELS_ADD)
    ap.add_argument("--out", default=LABELS_V5)
    ap.add_argument("--excluded", default=EXCLUDED_CSV)
    ap.add_argument("--trim-s", type=float, default=TRIM_S)
    ap.add_argument("--gap-s", type=float, default=GAP_S)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.labels) as f:
        data = json.load(f)
    idx = {r["filename"]: r for r in C.read_index()}
    wins = {c: clip_window(c, args.trim_s, args.gap_s) for c in C.CLIP_SPEC}

    add_recs = []
    if os.path.exists(args.add):
        with open(args.add) as f:
            add_recs = json.load(f)["frames"]

    rows = carried_rows(EXCLUDED_V4, "v4") + carried_rows(EXCLUDED_ADD, "add")
    kept: list[dict] = []
    stat = {c: {"trim": 0, "gap": 0, "train": 0, "valid": 0, "moved": 0,
                "added": 0} for c in C.CLIP_SPEC}

    for rec in data["frames"] + add_recs:
        clip = rec["clip"]
        win = wins[clip]
        t = time_of(rec, idx, win["fps"])
        split, why = place(t, win)
        is_add = rec["filename"].startswith("add_")
        st = stat[clip]
        if not split:
            key = "gap" if "dead band" in why else "trim"
            st[key] += 1
            rows.append({"stage": "v5", "split_v4": rec["split"], "clip": clip,
                         "filename": rec["filename"],
                         "reason": "split_gap" if key == "gap" else "trim",
                         "detail": why, "time_s": round(t, 2),
                         "n_outer": sum(1 for s in rec["shapes"]
                                        if s["cls"] == "gate_outer"),
                         "n_inner": sum(1 for s in rec["shapes"]
                                        if s["cls"] == "gate_inner")})
            continue
        st[split] += 1
        if is_add:
            st["added"] += 1
        elif split != rec["split"]:
            st["moved"] += 1
        rec["split"] = split
        rec["time_s"] = round(t, 4)
        kept.append(rec)

    order = {c: i for i, c in enumerate(C.CLIP_SPEC)}
    kept.sort(key=lambda r: (order[r["clip"]], r["frame_index"],
                             r["filename"]))
    rows.sort(key=lambda r: (r["stage"], order.get(r["clip"], 9), r["filename"]))

    print(f"{'clip':6s} {'window':>16s} {'bound':>7s} {'dead band':>15s}")
    for c, w in wins.items():
        print(f"{c:6s} [{w['lo']:5.1f},{w['hi']:6.1f}] {w['boundary']:7.1f} "
              f"{w['train_end']:6.1f}..{w['valid_from']:<7.1f}")

    print(f"\n{'clip':6s} {'trim':>5s} {'gap':>4s} {'train':>6s} {'valid':>6s} "
          f"{'moved':>6s} {'added':>6s}")
    tot = {k: 0 for k in ("trim", "gap", "train", "valid", "moved", "added")}
    for c, st in stat.items():
        print(f"{c:6s} {st['trim']:5d} {st['gap']:4d} {st['train']:6d} "
              f"{st['valid']:6d} {st['moved']:6d} {st['added']:6d}")
        for k in tot:
            tot[k] += st[k]
    print(f"{'TOTAL':6s} {tot['trim']:5d} {tot['gap']:4d} {tot['train']:6d} "
          f"{tot['valid']:6d} {tot['moved']:6d} {tot['added']:6d}")

    if args.dry_run:
        return

    data["frames"] = kept
    data["trim"] = {"trim_s": args.trim_s, "gap_s": args.gap_s,
                    "valid_tail_fraction": C.VALID_TAIL_FRACTION,
                    "windows": wins}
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
