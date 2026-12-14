#!/usr/bin/env python
"""Score runs/<name>/best.pt on the real valid split, side by side with HSV.

    python scripts/eval_real.py --name real_v1

Produces, under data/eval_<name>/:
    metrics.json            every number quoted in TRAIN_V1.md
    frames_valid.csv        per-frame GateNet and HSV scores
    frames_train.csv        per-frame GateNet scores on train
    label_suspects.csv      the 30 train frames the model disagrees with most
    overlays_valid/         one JPEG per valid frame: original | GT | prediction
    sheet_valid_*.jpg       contact sheets of the best and worst valid frames
    sheet_suspects.jpg      the top label-error candidates

Three choices worth knowing about before reading the numbers.

1. EVERYTHING IS SCORED AT 384x288, in the letterbox frame the network predicts
   in, against the GT that gnet.coco_data.rasterise draws there. The HSV
   baseline runs at the full 1640x1232 (its min_area_px=1500 was tuned there,
   and shrinking first would wipe out thin rims it would otherwise find) and its
   mask is then letterboxed down the same way the image is. So the two methods
   are compared against one identical target, but note the GT is rasterised from
   polygons at 4x supersample while HSV's mask is area-averaged from full res --
   a sub-pixel difference along the rim edge, not a systematic advantage.

2. THE FALSE-POSITIVE RATE NEEDS AN AREA, and any single area is arbitrary, so
   it is reported at 50 / 200 / 500 px^2 of connected prediction at 384x288
   (= 0.05 / 0.18 / 0.45 % of the frame). The 200 px^2 column is the headline:
   a real gate rim in this footage is 2000-20000 px^2, so 200 is safely "the
   model is pointing at something" and safely above JPEG speckle.

3. THE TRAIN DISAGREEMENT LIST IS RANKED BY SYMMETRIC-DIFFERENCE PIXELS, not by
   1 - IoU. Ranking by IoU puts a null frame where the model fired on a 6-pixel
   speck (IoU 0.0) above a frame where a whole gate is mislabelled (IoU 0.4),
   which is backwards for finding label errors. Pixels of disagreement is the
   quantity that actually correlates with "a human got this wrong".

KNOWN_SUSPECTS are the mislabels already found by eye during the v1 mask audit.
They are merged into label_suspects.csv with their reason so the list is one
file, per the instruction to fold them in rather than fix them now.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "tools", "labeling"))

import common as C                                    # noqa: E402

from gnet.coco_data import letterbox, load_coco       # noqa: E402
from gnet.real_dataset import GateCocoDataset, collate  # noqa: E402
from models.gatenet import build_model                # noqa: E402

FP_AREAS = (50, 200, 500)        # px^2 at 384x288
FP_HEADLINE = 200
NEAR_FRAC = 1 / 3.0              # top third of labelled frames by GT area

# found by eye in the v1 mask audit (scripts/check_coco_masks.py output), see
# data/review_train_v1/. Not fixed, only recorded.
KNOWN_SUSPECTS = {
    "track_016375.png": "Coca-Cola neon sign labelled as gate",
    "track_002447.png": "Coca-Cola neon sign labelled as gate",
    "g14_003036.png": "Subway sandwich poster (tomato/meat) labelled as gate, "
                      "2 components",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def pick_device(name: str) -> torch.device:
    if name == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable, falling back to CPU", file=sys.stderr)
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def max_component(mask: np.ndarray) -> float:
    """Area of the largest connected component, 0.0 for an empty mask."""
    m = (mask > 0.5).astype(np.uint8)
    if not m.any():
        return 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max())


def iou_of(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0.5, gt > 0.5
    u = np.logical_or(p, g).sum()
    if u == 0:
        return 1.0                  # correct empty prediction
    return float(np.logical_and(p, g).sum() / u)


def dice_of(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0.5, gt > 0.5
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / s)


def hsv_mask(path: str, dst_wh: tuple[int, int], cfg) -> np.ndarray:
    """The existing HSV pipeline's ring mask, letterboxed into the eval frame."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    shapes = C.extract_shapes(C.red_mask(img, cfg), cfg, eps_px=1.5)
    full = C.rasterise(shapes, img.shape[0], img.shape[1])
    small = letterbox(full.astype(np.float32), dst_wh, pad_value=0)
    return (small >= 0.5).astype(np.float32)


def panel(img_bgr: np.ndarray, mask: np.ndarray, title: str,
          colour: tuple[int, int, int]) -> np.ndarray:
    """One overlay panel with a caption bar, so the folder is self-describing."""
    out = img_bgr.copy()
    m = mask > 0.5
    if m.any():
        tint = np.zeros_like(out)
        tint[m] = colour
        out = cv2.addWeighted(out, 1.0, tint, 0.45, 0)
        cont = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST,
                                cv2.CHAIN_APPROX_SIMPLE)[-2]
        cv2.drawContours(out, cont, -1, colour, 1)
    bar = np.full((18, out.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([bar, out])


def triptych(img_bgr: np.ndarray, gt: np.ndarray, pred: np.ndarray,
             name: str, iou: float) -> np.ndarray:
    a = panel(img_bgr, np.zeros_like(gt), f"{name}", (0, 0, 0))
    b = panel(img_bgr, gt, "GT (green)", (0, 255, 0))
    c = panel(img_bgr, pred, f"pred (red)  IoU {iou:.3f}", (0, 0, 255))
    pad = np.full((a.shape[0], 3, 3), 24, np.uint8)
    return np.hstack([a, pad, b, pad, c])


def sheet(images: list[np.ndarray], cols: int = 2, pad: int = 6) -> np.ndarray:
    if not images:
        return np.zeros((1, 1, 3), np.uint8)
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    out = np.full((rows * (h + pad) - pad, cols * (w + pad) - pad, 3), 24, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h))
        out[r * (h + pad):r * (h + pad) + h, c * (w + pad):c * (w + pad) + w] = im
    return out


def denorm(x: torch.Tensor) -> np.ndarray:
    """Dataset tensor -> HxWx3 BGR uint8.

    GateCocoDataset emits RGB/255 in CHW, so this has to undo BOTH the scale and
    the channel order; skipping the cvtColor silently swaps red and blue, which
    on red-gate footage looks like a plausible image and would quietly make
    every overlay wrong.
    """
    a = x.detach().cpu().numpy().transpose(1, 2, 0)
    rgb = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def summarise(ious: list[float]) -> dict:
    if not ious:
        return {"n": 0, "mean": float("nan"), "median": float("nan")}
    a = np.asarray(ious, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()),
            "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
            "min": float(a.min()), "max": float(a.max())}


# --------------------------------------------------------------------------- #
# inference over a split
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_split(model, ds, device, batch_size: int, workers: int
                  ) -> list[dict]:
    """One record per frame: meta + the GT/pred masks kept as uint8."""
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=workers, collate_fn=collate)
    recs: list[dict] = []
    model.train(False)
    for x, y, metas in dl:
        prob = torch.sigmoid(model(x.to(device), return_logits=True)[-1])
        prob = prob.float().cpu().numpy()
        gt = y.numpy()
        for i, meta in enumerate(metas):
            p = (prob[i, 0] > 0.5).astype(np.uint8)
            g = (gt[i, 0] > 0.5).astype(np.uint8)
            recs.append({**meta, "pred": p, "gt": g,
                         "image": denorm(x[i]),
                         "gt_area": float(g.sum()),
                         "pred_area": float(p.sum()),
                         "iou": iou_of(p, g), "dice": dice_of(p, g),
                         "pred_max_comp": max_component(p),
                         "sym_diff": float(np.logical_xor(p > 0, g > 0).sum())})
    return recs


@torch.no_grad()
def time_inference(model, ds, device, n: int = 60, warmup: int = 15) -> dict:
    """Single-frame latency, which is what matters for a drone, not throughput."""
    model.train(False)
    xs = [ds[i][0].unsqueeze(0).to(device) for i in range(min(len(ds), n + warmup))]
    sync = (torch.mps.synchronize if device.type == "mps"
            else torch.cuda.synchronize if device.type == "cuda" else lambda: None)
    for x in xs[:warmup]:
        model(x, return_logits=True)
    sync()
    times = []
    for x in xs[warmup:]:
        t0 = time.perf_counter()
        model(x, return_logits=True)
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(times)
    return {"n": int(a.size), "mean_ms": float(a.mean()),
            "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "min_ms": float(a.min()), "fps_median": float(1000.0 / np.median(a))}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="data/roboflow_export_v1")
    ap.add_argument("--png-root", default="data/frames")
    ap.add_argument("--name", default="real_v1")
    ap.add_argument("--ckpt", default="", help="default runs/<name>/best.pt")
    ap.add_argument("--out", default="", help="default data/eval_<name>")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--no-hsv", action="store_true", help="skip the baseline")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()

    ckpt_path = args.ckpt or os.path.join("runs", args.name, "best.pt")
    out_dir = args.out or os.path.join("data", f"eval_{args.name}")
    ov_dir = os.path.join(out_dir, "overlays_valid")
    os.makedirs(ov_dir, exist_ok=True)
    device = pick_device(args.device)
    size = (args.width, args.height)

    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(width_factor=ck.get("width_factor", 4.0)).to(device)
    model.load_state_dict(ck["model"])
    print(f"{ckpt_path}: epoch {ck.get('epoch')}, "
          f"val_iou_lab {ck.get('val_iou_lab', float('nan')):.4f}, "
          f"params {model.num_parameters():,}")

    png_root = args.png_root or None
    splits = {}
    for split in ("valid", "train"):
        d = os.path.join(args.export, split)
        frames = load_coco(os.path.join(d, "_annotations.coco.json"))
        ds = GateCocoDataset(d, frames, size, None, seed=0, png_root=png_root)
        splits[split] = (frames, ds)

    # ---------------- valid: GateNet ---------------- #
    va_frames, va_ds = splits["valid"]
    print(f"\nvalid: {len(va_ds)} frames, predicting...", flush=True)
    recs = predict_split(model, va_ds, device, args.batch_size, args.workers)

    # ---------------- valid: HSV baseline ---------------- #
    if not args.no_hsv:
        cfg = C.RedConfig.from_json(C.HSV_JSON)
        print(f"HSV baseline ({C.HSV_JSON}) on the same {len(recs)} frames...",
              flush=True)
        t0 = time.perf_counter()
        for i, r in enumerate(recs):
            h = hsv_mask(va_ds.paths[r["index"]], size, cfg)
            r["hsv"] = (h > 0.5).astype(np.uint8)
            r["hsv_iou"] = iou_of(r["hsv"], r["gt"])
            r["hsv_dice"] = dice_of(r["hsv"], r["gt"])
            r["hsv_area"] = float(r["hsv"].sum())
            r["hsv_max_comp"] = max_component(r["hsv"])
        dt = (time.perf_counter() - t0) / max(1, len(recs)) * 1000.0
        print(f"  HSV: {dt:.1f} ms/frame (full res, single-threaded CPU)")
    else:
        dt = float("nan")

    lab = [r for r in recs if r["gt_area"] > 0]
    null = [r for r in recs if r["gt_area"] == 0]

    # near = top third of labelled frames by GT rim area
    areas = sorted((r["gt_area"] for r in lab), reverse=True)
    near_cut = areas[max(0, int(len(areas) * NEAR_FRAC) - 1)] if areas else 0.0
    for r in lab:
        r["bucket"] = "near" if r["gt_area"] >= near_cut else "far"

    def group(rows, key="iou"):
        return summarise([r[key] for r in rows])

    metrics = {
        "checkpoint": {"path": ckpt_path, "epoch": ck.get("epoch"),
                       "val_iou_lab": ck.get("val_iou_lab"),
                       "val_iou_all": ck.get("val_iou_all"),
                       "parameters": model.num_parameters(),
                       "width_factor": ck.get("width_factor")},
        "eval": {"size": list(size), "device": str(device),
                 "n_valid": len(recs), "n_labelled": len(lab), "n_null": len(null),
                 "near_cut_px": near_cut, "near_frac": NEAR_FRAC,
                 "fp_areas_px": list(FP_AREAS), "fp_headline_px": FP_HEADLINE},
        "gatenet": {"labelled_all": group(lab),
                    "by_clip": {c: group([r for r in lab if r["clip"] == c])
                                for c in sorted({r["clip"] for r in lab})},
                    "by_bucket": {b: group([r for r in lab if r["bucket"] == b])
                                  for b in ("near", "far")},
                    "dice_labelled": group(lab, "dice"),
                    "iou_all_frames": group(recs)},
    }
    for a in FP_AREAS:
        fp = [r for r in null if r["pred_max_comp"] >= a]
        metrics["gatenet"].setdefault("null_fp_rate", {})[str(a)] = {
            "n_fired": len(fp), "n_null": len(null),
            "rate": (len(fp) / len(null)) if null else float("nan")}
    metrics["gatenet"]["null_pred_area"] = summarise(
        [r["pred_area"] for r in null])
    metrics["gatenet"]["null_max_comp"] = summarise(
        [r["pred_max_comp"] for r in null])

    if not args.no_hsv:
        metrics["hsv"] = {
            "config": C.HSV_JSON, "ms_per_frame_cpu_fullres": dt,
            "labelled_all": group(lab, "hsv_iou"),
            "by_clip": {c: group([r for r in lab if r["clip"] == c], "hsv_iou")
                        for c in sorted({r["clip"] for r in lab})},
            "by_bucket": {b: group([r for r in lab if r["bucket"] == b], "hsv_iou")
                          for b in ("near", "far")},
            "dice_labelled": group(lab, "hsv_dice"),
            "iou_all_frames": group(recs, "hsv_iou"),
            "null_pred_area": summarise([r["hsv_area"] for r in null]),
            "null_max_comp": summarise([r["hsv_max_comp"] for r in null])}
        for a in FP_AREAS:
            fp = [r for r in null if r["hsv_max_comp"] >= a]
            metrics["hsv"].setdefault("null_fp_rate", {})[str(a)] = {
                "n_fired": len(fp), "n_null": len(null),
                "rate": (len(fp) / len(null)) if null else float("nan")}

    # ---------------- speed ---------------- #
    print("\ntiming single-frame inference...", flush=True)
    metrics["speed"] = time_inference(model, va_ds, device)
    print(f"  GateNet {device}: median {metrics['speed']['median_ms']:.1f} ms "
          f"({metrics['speed']['fps_median']:.1f} fps), "
          f"p95 {metrics['speed']['p95_ms']:.1f} ms")

    # ---------------- per-frame CSV + overlays ---------------- #
    cols = ["name", "clip", "is_null", "bucket", "gt_area", "iou", "dice",
            "pred_area", "pred_max_comp", "sym_diff"]
    if not args.no_hsv:
        cols += ["hsv_iou", "hsv_dice", "hsv_area", "hsv_max_comp"]
    with open(os.path.join(out_dir, "frames_valid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(recs, key=lambda r: (r["clip"], r["name"])):
            w.writerow({**r, "bucket": r.get("bucket", "null")})

    if not args.no_overlays:
        for r in recs:
            im = triptych(r["image"], r["gt"], r["pred"], r["name"], r["iou"])
            cv2.imwrite(os.path.join(ov_dir, f"{r['clip']}_{r['name']}.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        worst = sorted(lab, key=lambda r: r["iou"])[:8]
        best = sorted(lab, key=lambda r: -r["iou"])[:8]
        loud = sorted(null, key=lambda r: -r["pred_max_comp"])[:8]
        for tag, rows in (("worst", worst), ("best", best), ("null", loud)):
            ims = [triptych(r["image"], r["gt"], r["pred"], r["name"], r["iou"])
                   for r in rows]
            if ims:
                cv2.imwrite(os.path.join(out_dir, f"sheet_valid_{tag}.jpg"),
                            sheet(ims, cols=1), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"overlays -> {ov_dir} ({len(recs)} files)")

    # ---------------- train disagreement ---------------- #
    tr_frames, tr_ds = splits["train"]
    print(f"\ntrain: {len(tr_ds)} frames, predicting for the suspect list...",
          flush=True)
    tr_recs = predict_split(model, tr_ds, device, args.batch_size, args.workers)
    with open(os.path.join(out_dir, "frames_train.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "clip", "is_null", "gt_area",
                                          "iou", "dice", "pred_area",
                                          "pred_max_comp", "sym_diff"],
                           extrasaction="ignore")
        w.writeheader()
        for r in sorted(tr_recs, key=lambda r: -r["sym_diff"]):
            w.writerow(r)

    # Two rankings, because they answer different questions.
    #
    # "the 30 frames where prediction and label differ most" is the literal
    # deliverable, but on this data its top is dominated by null bg frames where
    # the model fires on the red BURGERRY storefront wall. Those are MODEL false
    # positives, not label errors -- the frames are correctly empty. Calling
    # them "missing label?" would invert the finding, so `kind` stays neutral
    # and the report names them for what inspection showed.
    #
    # Genuine polygon mislabels (Coca-Cola, the Subway poster) live among frames
    # that DO carry a label, so those get their own ranking.
    def build(ranked_rows, k):
        top = ranked_rows[:k]
        chosen = {r["name"] for r in top}
        extra = [r for r in ranked_rows if r["name"] in KNOWN_SUSPECTS
                 and r["name"] not in chosen]
        n_top = len(top)
        rows = []
        for i, r in enumerate(top + extra):
            kind = ("pred on an empty label (model FP, or a missing label)"
                    if r["gt_area"] == 0 else
                    "label with no prediction (model miss, or a phantom label)"
                    if r["pred_area"] == 0 else
                    "poor overlap (geometry, or a different object labelled)")
            rows.append({"rank": (i + 1) if i < n_top else "known",
                         "name": r["name"], "clip": r["clip"],
                         "is_null_label": int(r["gt_area"] == 0),
                         "sym_diff_px": int(r["sym_diff"]),
                         "iou": round(r["iou"], 4),
                         "gt_area": int(r["gt_area"]),
                         "pred_area": int(r["pred_area"]),
                         "pred_max_comp": int(r["pred_max_comp"]),
                         "kind": kind,
                         "known_note": KNOWN_SUSPECTS.get(r["name"], "")})
        return rows, top + extra, [r["name"] for r in extra]

    ranked = sorted(tr_recs, key=lambda r: -r["sym_diff"])
    ranked_lab = [r for r in ranked if r["gt_area"] > 0]
    for fname, sheet_name, (rows, picked, _) in (
            ("label_suspects.csv", "sheet_suspects_all.jpg",
             build(ranked, args.topk)),
            ("label_suspects_labelled.csv", "sheet_suspects_labelled.jpg",
             build(ranked_lab, args.topk))):
        with open(os.path.join(out_dir, fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["name"])
            w.writeheader()
            w.writerows(rows)
        ims = [triptych(r["image"], r["gt"], r["pred"], r["name"], r["iou"])
               for r in picked[:12]]
        if ims:
            cv2.imwrite(os.path.join(out_dir, sheet_name), sheet(ims, cols=1),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    rows, _, extra_names = build(ranked, args.topk)

    metrics["train"] = {
        "n": len(tr_recs),
        "iou_labelled": group([r for r in tr_recs if r["gt_area"] > 0]),
        "suspects_topk": args.topk,
        "suspects_known_added": extra_names,
        "suspect_kinds": {k: sum(1 for r in rows if r["kind"] == k)
                          for k in {r["kind"] for r in rows}}}

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ---------------- console report ---------------- #
    g, hs = metrics["gatenet"], metrics.get("hsv")
    print(f"\n{'':22s} {'GateNet':>16s}" + (f" {'HSV':>16s}" if hs else ""))
    print(f"{'labelled IoU (mean)':22s} {g['labelled_all']['mean']:16.4f}"
          + (f" {hs['labelled_all']['mean']:16.4f}" if hs else ""))
    print(f"{'labelled IoU (median)':22s} {g['labelled_all']['median']:16.4f}"
          + (f" {hs['labelled_all']['median']:16.4f}" if hs else ""))
    for c, s in g["by_clip"].items():
        label = "  clip {} (n={})".format(c, s["n"])
        line = f"{label:22s} {s['mean']:16.4f}"
        if hs:
            line += f" {hs['by_clip'][c]['mean']:16.4f}"
        print(line)
    for b in ("near", "far"):
        s = g["by_bucket"][b]
        label = "  {} (n={})".format(b, s["n"])
        line = f"{label:22s} {s['mean']:16.4f}"
        if hs:
            line += f" {hs['by_bucket'][b]['mean']:16.4f}"
        print(line)
    fr = g["null_fp_rate"][str(FP_HEADLINE)]
    line = (f"{f'null FP rate (>={FP_HEADLINE}px)':22s} "
            f"{fr['rate']:16.4f}")
    if hs:
        line += f" {hs['null_fp_rate'][str(FP_HEADLINE)]['rate']:16.4f}"
    print(line + f"   [{fr['n_fired']}/{fr['n_null']} frames]")
    print(f"\nwrote {out_dir}/metrics.json, frames_valid.csv, "
          f"frames_train.csv, label_suspects.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
