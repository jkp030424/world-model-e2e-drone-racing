#!/usr/bin/env python
"""False positives on negatives, and a look at the frames the filters threw out.

    python scripts/eval_hard.py --name real_v1

Two blocks, both comparing GateNet against the existing HSV method.

PART 1 -- FALSE POSITIVES ON FRAMES THAT CONTAIN NO GATE.
  Frame sets: the valid split's null frames, and every bg-clip train frame.
  For each, both methods' detected pixel count and the share of frames that
  fire at all. Frames are then split by whether a RED WALL is physically in
  shot, because that is the only interesting axis here: on a negative with no
  red in it both methods trivially score zero, and averaging those in would
  hide the failure. "Red wall" is decided from the IMAGE, not from any label:
  the largest red component is >= 25000 px at full res (~1.2% of the frame),
  which is exclude_frames.py's block_area. Its companion fill >= 0.65 test is
  NOT applied -- see red_wall_in() for why it would misfile the very frames
  this grouping exists to isolate.

  Note bg is the one clip whose null frames were NEVER auto-excluded (see the
  exclude_frames.py docstring), so the BURGERRY storefront wall survives in
  train as a hard negative. That makes bg the honest test of whether the model
  learned "red" or learned "rim".

PART 2 -- THE EXCLUDED FRAMES, SIDE BY SIDE, NO GROUND TRUTH.
  122 frames were dropped from the dataset by the solid_red_block /
  wall_fused_gate geometry filters, i.e. precisely the frames where red paint
  is present but is not a clean gate. They carry no usable label -- that is why
  they were dropped -- so there is nothing to score against and this block is
  deliberately qualitative: original | HSV | GateNet, for eyes only.

  This is the one place the valid-set comparison can be cross-checked. The
  valid set was built by removing these frames, so it cannot show how either
  method behaves on them; a near-tie on valid is consistent with both a real
  tie and with the benchmark having had its hard cases filtered away.

Sampling for part 2 is stratified by reason and then by clip, with a fixed
seed, so the 30 frames are reproducible and are not 30 consecutive frames of
one pan across the same wall.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "labeling"))

import common as C                                     # noqa: E402
from eval_real import (FP_HEADLINE, denorm, hsv_mask, max_component,  # noqa: E402
                       panel, pick_device, sheet, summarise)
from gnet.coco_data import Frame, load_coco            # noqa: E402
from gnet.real_dataset import GateCocoDataset, collate  # noqa: E402
from models.gatenet import build_model                 # noqa: E402
from torch.utils.data import DataLoader                # noqa: E402

# exclude_frames.py THRESHOLDS, reused verbatim so "red wall" means here what
# it meant when these frames were removed from the dataset.
BLOCK_AREA = 25000.0
BLOCK_FILL = 0.65
HARD_REASONS = ("solid_red_block", "wall_fused_gate",
                "solid_red_block+wall_fused_gate")


def red_wall_in(img_bgr: np.ndarray, cfg) -> dict:
    """Largest solid red slab in the image, by the exclusion filter's rule."""
    m = C.red_mask(img_bgr, cfg)
    found = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours, hier = found[-2], found[-1]
    best = {"area": 0.0, "fill": 0.0}
    if hier is None:
        return {**best, "is_wall": False}
    for i, c in enumerate(contours):
        if hier[0][i][3] != -1:                 # a hole, not a blob
            continue
        blob = np.zeros(m.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 1, -1)
        child = hier[0][i][2]
        while child != -1:                      # punch the holes back out
            cv2.drawContours(blob, [contours[child]], -1, 0, -1)
            child = hier[0][child][0]
        blob &= m
        area = float(blob.sum())
        hull = cv2.contourArea(cv2.convexHull(c))
        fill = area / max(hull, 1.0)
        if area >= best["area"]:
            best = {"area": area, "fill": fill}
    # AREA ONLY, deliberately dropping exclude_frames.py's fill >= 0.65 half of
    # the rule. That fill test exists to tell a gate RIM (band-shaped, fill
    # ~0.3) from a solid slab, and every frame grouped here is a null frame, so
    # there is no gate for it to protect against -- all it does is punish a wall
    # that happens to be occluded. Measured: bg_001050 is 323813 px of red at
    # fill 0.63 and bg_000817 is 58259 px at fill 0.31; both are unmistakably
    # the BURGERRY wall, and both were being filed under "no red wall", which
    # would have put the model's worst false positives in the clean group and
    # inverted the comparison. Fill is still reported per frame in
    # negatives.csv so the call stays auditable.
    best["is_wall"] = bool(best["area"] >= BLOCK_AREA)
    return best


def frames_from_names(rows: list[dict]) -> list[Frame]:
    """Label-free Frame records so raw images go through the training preproc.

    Reusing GateCocoDataset rather than re-implementing the letterbox is the
    point: any drift between this script's preprocessing and the one the model
    was trained with would show up as a fake accuracy difference.
    """
    out = []
    for r in rows:
        p = os.path.join(ROOT, "data", "frames", r["clip"], r["filename"])
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(p)
        out.append(Frame(r["filename"], im.shape[1], im.shape[0], [], []))
    return out


@torch.no_grad()
def predict(model, ds, device, batch_size: int, workers: int) -> list[dict]:
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=workers, collate_fn=collate)
    recs = []
    model.train(False)
    for x, y, metas in dl:
        prob = torch.sigmoid(model(x.to(device), return_logits=True)[-1])
        prob = prob.float().cpu().numpy()
        for i, meta in enumerate(metas):
            p = (prob[i, 0] > 0.5).astype(np.uint8)
            recs.append({**meta, "pred": p, "image": denorm(x[i]),
                         "pred_area": float(p.sum()),
                         "pred_max_comp": max_component(p)})
    return recs


def fp_block(rows: list[dict], key_area: str, key_comp: str) -> dict:
    fired = [r for r in rows if r[key_comp] >= FP_HEADLINE]
    return {"n_frames": len(rows),
            "n_fired": len(fired),
            "fire_rate": (len(fired) / len(rows)) if rows else float("nan"),
            "px_per_frame": summarise([r[key_area] for r in rows]),
            "max_comp": summarise([r[key_comp] for r in rows])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="data/roboflow_export_v1")
    ap.add_argument("--png-root", default="data/frames")
    ap.add_argument("--name", default="real_v1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--excluded", default="data/excluded_v6.csv")
    ap.add_argument("--n-hard", type=int, default=30)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt_path = args.ckpt or os.path.join("runs", args.name, "best.pt")
    out_dir = args.out or os.path.join("data", f"eval_{args.name}")
    hard_dir = os.path.join(out_dir, "hard_excluded")
    os.makedirs(hard_dir, exist_ok=True)
    device = pick_device(args.device)
    size = (args.width, args.height)
    cfg = C.RedConfig.from_json(C.HSV_JSON)

    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(width_factor=ck.get("width_factor", 4.0)).to(device)
    model.load_state_dict(ck["model"])
    print(f"{ckpt_path}: epoch {ck.get('epoch')}, "
          f"val_iou_lab {ck.get('val_iou_lab', float('nan')):.4f}")

    png_root = args.png_root or None
    report: dict = {"checkpoint": ckpt_path, "epoch": ck.get("epoch"),
                    "red_wall_rule": {"block_area_px_fullres": BLOCK_AREA,
                                      "block_fill": BLOCK_FILL,
                                      "source": "exclude_frames.py THRESHOLDS"},
                    "fp_min_comp_px": FP_HEADLINE}

    # ------------------------------------------------------------------ #
    # PART 1 -- negatives
    # ------------------------------------------------------------------ #
    groups: dict[str, tuple[list, GateCocoDataset]] = {}
    for split in ("valid", "train"):
        d = os.path.join(args.export, split)
        frames = load_coco(os.path.join(d, "_annotations.coco.json"))
        if split == "valid":
            sel = [f for f in frames if f.is_null]
            tag = "valid_null"
        else:
            sel = [f for f in frames if f.clip == "bg"]
            tag = "train_bg"
        groups[tag] = (sel, GateCocoDataset(d, sel, size, None, seed=0,
                                            png_root=png_root))

    rows_all = []
    for tag, (sel, ds) in groups.items():
        print(f"\n{tag}: {len(ds)} frames", flush=True)
        recs = predict(model, ds, device, args.batch_size, args.workers)
        for r in recs:
            path = ds.paths[r["index"]]
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            wall = red_wall_in(img, cfg)
            h = hsv_mask(path, size, cfg)
            r.update({"group": tag, "red_wall": wall["is_wall"],
                      "wall_area": wall["area"], "wall_fill": wall["fill"],
                      "hsv_area": float(h.sum()),
                      "hsv_max_comp": max_component(h),
                      "gt_is_null": True})
            rows_all.append(r)

    report["negatives"] = {}
    for tag in groups:
        g = [r for r in rows_all if r["group"] == tag]
        for sub, rows in (("all", g),
                          ("red_wall", [r for r in g if r["red_wall"]]),
                          ("no_red_wall", [r for r in g if not r["red_wall"]])):
            report["negatives"].setdefault(tag, {})[sub] = {
                "gatenet": fp_block(rows, "pred_area", "pred_max_comp"),
                "hsv": fp_block(rows, "hsv_area", "hsv_max_comp")}

    with open(os.path.join(out_dir, "negatives.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "name", "clip", "red_wall",
                                          "wall_area", "wall_fill", "pred_area",
                                          "pred_max_comp", "hsv_area",
                                          "hsv_max_comp"],
                           extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows_all, key=lambda r: (r["group"], -r["pred_area"])):
            w.writerow(r)

    print(f"\n{'group / subset':28s} {'n':>4s} "
          f"{'Net fire':>9s} {'HSV fire':>9s} {'Net px':>9s} {'HSV px':>9s}")
    for tag in groups:
        for sub in ("all", "red_wall", "no_red_wall"):
            b = report["negatives"][tag][sub]
            n = b["gatenet"]["n_frames"]
            if not n:
                continue
            print(f"{tag + ' / ' + sub:28s} {n:4d} "
                  f"{b['gatenet']['fire_rate']:9.3f} {b['hsv']['fire_rate']:9.3f} "
                  f"{b['gatenet']['px_per_frame']['mean']:9.1f} "
                  f"{b['hsv']['px_per_frame']['mean']:9.1f}")

    # ------------------------------------------------------------------ #
    # PART 2 -- excluded frames, qualitative
    # ------------------------------------------------------------------ #
    cand = [r for r in csv.DictReader(open(os.path.join(ROOT, args.excluded)))
            if r["reason"] in HARD_REASONS]
    rng = random.Random(args.seed)
    by_reason: dict[str, list] = {}
    for r in cand:
        by_reason.setdefault(r["reason"], []).append(r)
    # proportional over reasons, then spread over clips inside each reason
    picked: list[dict] = []
    for reason, rows in sorted(by_reason.items()):
        quota = max(1, round(args.n_hard * len(rows) / len(cand)))
        by_clip: dict[str, list] = {}
        for r in rows:
            by_clip.setdefault(r["clip"], []).append(r)
        for v in by_clip.values():
            rng.shuffle(v)
        order = sorted(by_clip)
        i = 0
        while len([p for p in picked if p["reason"] == reason]) < quota and \
                any(by_clip[c] for c in order):
            c = order[i % len(order)]
            if by_clip[c]:
                picked.append(by_clip[c].pop())
            i += 1
    picked = picked[:args.n_hard]
    mix = {k: sum(1 for p in picked if p["reason"] == k) for k in sorted(by_reason)}
    mix_str = ", ".join("{}={}".format(k, v) for k, v in mix.items())
    print(f"\nhard set: {len(picked)} of {len(cand)} excluded frames ({mix_str})")

    hard_frames = frames_from_names(picked)
    hard_ds = GateCocoDataset(os.path.join(args.export, "train"), hard_frames,
                              size, None, seed=0, png_root=png_root)
    hrecs = predict(model, hard_ds, device, args.batch_size, args.workers)

    # keyed on the dataset index rather than zipped: predict() returns records
    # in DataLoader order, which is only incidentally the order of `picked`.
    hard_rows, tiles = [], []
    for r in sorted(hrecs, key=lambda r: r["index"]):
        meta = picked[r["index"]]
        path = hard_ds.paths[r["index"]]
        h = hsv_mask(path, size, cfg)
        img = r["image"]
        trip = np.hstack([
            panel(img, np.zeros_like(h), f"{meta['filename']}  [{meta['reason']}]",
                  (0, 0, 0)),
            np.full((img.shape[0] + 18, 3, 3), 24, np.uint8),
            panel(img, h, f"HSV  {int(h.sum())} px", (255, 0, 0)),
            np.full((img.shape[0] + 18, 3, 3), 24, np.uint8),
            panel(img, r["pred"], f"GateNet  {int(r['pred_area'])} px", (0, 0, 255))])
        cv2.imwrite(os.path.join(hard_dir, f"{meta['clip']}_{meta['filename']}.jpg"),
                    trip, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tiles.append(trip)
        hard_rows.append({"filename": meta["filename"], "clip": meta["clip"],
                          "split_before": meta["split"], "reason": meta["reason"],
                          "hsv_px": int(h.sum()),
                          "hsv_max_comp": int(max_component(h)),
                          "gatenet_px": int(r["pred_area"]),
                          "gatenet_max_comp": int(r["pred_max_comp"])})

    with open(os.path.join(out_dir, "hard_excluded.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hard_rows[0]))
        w.writeheader()
        w.writerows(hard_rows)
    for i in range(0, len(tiles), 10):
        cv2.imwrite(os.path.join(out_dir, f"sheet_hard_{i // 10 + 1}.jpg"),
                    sheet(tiles[i:i + 10], cols=1), [cv2.IMWRITE_JPEG_QUALITY, 85])

    hsv_px = [r["hsv_px"] for r in hard_rows]
    net_px = [r["gatenet_px"] for r in hard_rows]
    report["hard_excluded"] = {
        "n": len(hard_rows), "pool": len(cand),
        "by_reason": {k: sum(1 for p in picked if p["reason"] == k)
                      for k in sorted(by_reason)},
        "hsv_px": summarise(hsv_px), "gatenet_px": summarise(net_px),
        "hsv_fired": sum(1 for r in hard_rows if r["hsv_max_comp"] >= FP_HEADLINE),
        "gatenet_fired": sum(1 for r in hard_rows
                             if r["gatenet_max_comp"] >= FP_HEADLINE)}
    print(f"  HSV     fires on {report['hard_excluded']['hsv_fired']}/{len(hard_rows)}"
          f", mean {np.mean(hsv_px):8.1f} px")
    print(f"  GateNet fires on {report['hard_excluded']['gatenet_fired']}/{len(hard_rows)}"
          f", mean {np.mean(net_px):8.1f} px")

    with open(os.path.join(out_dir, "hard_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {out_dir}/hard_metrics.json, negatives.csv, "
          f"hard_excluded.csv, hard_excluded/ ({len(tiles)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
