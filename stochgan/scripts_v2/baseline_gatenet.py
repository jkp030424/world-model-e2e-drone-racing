"""The GateNet baseline: what the policy already lives with on the real side.

The generator's job is not to be perfect, it is to be no worse than the
perception the policy already flies on. So the same metrics v2 measures on G
are measured here on GateNet itself, both sides down the identical flight fast
path to 64x64:

  ground truth   labels_v6 valid polygons, rasterised at 1640x1232, then
                 INTER_AREA to 384x288 and through the same single remap
  prediction     the frame at 1640x1232, INTER_AREA to 384x288, GateNet,
                 sigmoid >= 0.5, through the same single remap

GT is pushed through the same resampling as the prediction on purpose. A GT
rasterised directly at 64x64 would be sharper than anything the fast path can
produce, and the gap would then be measuring the remap rather than GateNet.

The mask is the gate BORDER: union(gate_outer) minus union(gate_inner), the
subtraction global per image, which is how gnet/coco_data.py builds GateNet's
own training target. (With these labels every gate_inner's parent is a
gate_outer index, so global and per-pair subtraction give the same mask.)

Writes out/v2/baseline/baseline.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))

GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"
HANDOFF_B = os.path.join(GATENET, "legacy", "handoff_boseong_v1_384x288")  # moved 2026-11-18 (v2 bundle replaced it)

import metrics_v2 as M                                     # noqa: E402
from build_real_v2 import FastPath                         # noqa: E402

NET_W, NET_H = 384, 288


def rasterize_gt(rec: dict) -> np.ndarray:
    """labels_v6 shapes -> (H,W) uint8 {0,255} border mask at full resolution."""
    H, W = int(rec["height"]), int(rec["width"])
    shapes = rec.get("shapes") or []
    outer = [np.asarray(s["points"], np.int32) for s in shapes
             if s.get("cls") == "gate_outer"]
    inner = [np.asarray(s["points"], np.int32) for s in shapes
             if s.get("cls") == "gate_inner"]
    gt = np.zeros((H, W), np.uint8)
    if outer:
        cv2.fillPoly(gt, outer, 255)
    if inner:
        cv2.fillPoly(gt, inner, 0)
    return gt


def paired_blob_rows(gt: np.ndarray, pred: np.ndarray, size: int,
                     blank: int) -> list[dict]:
    """One row per GT blob: its category, size bucket and thickness in -> out.

    Identical in construction to eval_v2.score_blobs so the two are comparable
    blob for blob: the output thickness is measured on what the pipeline drew
    WITHIN a 5x5 dilation of that blob, not over the whole frame, so a band
    that survives thinner is measured as thinner rather than as missing.

    GateNet's frames carry no view angle, so a blob is A_far or B_clipped by
    whether it touches the live-area edge; there is no C_sideon here. v1's
    baseline split them the same way.
    """
    ker5 = np.ones((5, 5), np.uint8)
    rows = []
    for i in range(len(gt)):
        n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(
            (gt[i] > 0).astype(np.uint8), 8)
        for k in range(1, n_lab):
            x, y, bw, bh, area = stt[k]
            bucket = M.size_bucket(max(bw, bh))
            if bucket is None:
                continue
            comp = lab == k
            near = cv2.dilate(comp.astype(np.uint8), ker5) > 0
            edge = M.touches_edge(x, y, bw, bh, size, blank)
            inter = int((comp & (pred[i] > 0)).sum())
            rows.append({"frame": i, "cat": "B_clipped" if edge else "A_far",
                         "bucket": bucket, "extent": int(max(bw, bh)),
                         "area": int(area), "edge": bool(edge),
                         "survive": float(inter > 0),
                         "substantial": float(inter >= 0.5 * comp.sum()),
                         "thick_in": M.thickness(comp),
                         "thick_out_draws": [M.thickness((pred[i] > 0) & near)]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(GATENET, "data/labels_v6.json"))
    ap.add_argument("--frames", default=os.path.join(GATENET, "data/frames"))
    ap.add_argument("--ckpt", default=os.path.join(GATENET, "runs/real_v1/best.pt"))
    ap.add_argument("--remap", default=os.path.join(
        HANDOFF_B, "configs/remap_384x288_to_64.npz"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="out/v2/baseline")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    fp = FastPath(a.ckpt, a.remap, a.device)
    size = int(fp.remap_meta["size"])
    blank = int(fp.remap_meta["blank_rows"])

    recs = [r for r in json.load(open(a.labels))["frames"]
            if r["split"] == a.split]
    gts, preds, names, clips = [], [], [], []
    null_fp = []            # frames labelled gate-free: pure false-positive rate
    skipped = 0
    for rec in recs:
        path = os.path.join(a.frames, rec["clip"], rec["filename"])
        img = cv2.imread(path)
        if img is None:
            skipped += 1
            continue
        small = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
        pred255 = fp.net_batch([fp.preprocess(small)])[0]
        pred64 = fp.to64(pred255)

        gt_full = rasterize_gt(rec)
        gt_small = cv2.resize(gt_full, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
        gt64 = fp.to64(((gt_small >= 128).astype(np.uint8)) * 255)

        if not gt64.any():
            # no gate survives to 64x64 -- not a geometry sample, but it is a
            # clean read on how much GateNet invents where there is nothing
            null_fp.append(int(cv2.connectedComponentsWithStats(
                pred64.astype(np.uint8), 8)[0] - 1))
            continue
        gts.append(gt64)
        preds.append(pred64)
        names.append(rec["filename"])
        clips.append(rec["clip"])

    gt = np.stack(gts)
    pred = np.stack(preds)
    clips = np.array(clips)
    print(f"\n{len(gt)} {a.split} frames with a labelled gate at 64x64 "
          f"({len(null_fp)} gate-free, {skipped} image files missing)")

    res = {"split": a.split, "n_frames": int(len(gt)),
           "n_gate_free_frames": len(null_fp),
           "path": "flight fast path (1640x1232 -> 384x288 -> remap -> 64x64)",
           "remap": a.remap, "gatenet_ckpt": a.ckpt}

    # 1) geometry: GT vs GateNet
    j = M.iou(gt, pred)
    res["geometry_iou"] = {"mean": float(j.mean()), "std": float(j.std()),
                           "p5": float(np.percentile(j, 5)),
                           "p50": float(np.median(j)),
                           "p95": float(np.percentile(j, 95)),
                           "frac_below_0.5": float((j < 0.5).mean())}
    res["geometry_tol1"] = M.tolerant(gt, pred, 1)
    t = res["geometry_tol1"]
    print(f"\ngeometry (GT vs GateNet, both via the fast path)")
    print(f"  strict IoU   {j.mean():.4f}   p5 {np.percentile(j, 5):.3f}  "
          f"p50 {np.median(j):.3f}  <0.5 in {(j < 0.5).mean():.1%} of frames")
    print(f"  1px slack    IoU {t['iou_dilated']:.4f}  "
          f"precision {t['precision']:.4f}  recall {t['recall']:.4f}")

    # 2) thickness by size bucket, GT and prediction as populations
    rows_gt = M.blob_rows(gt, size, blank)
    rows_pr = M.blob_rows(pred, size, blank)
    res["thickness_gt"] = M.thickness_by_bucket(rows_gt)
    res["thickness_pred"] = M.thickness_by_bucket(rows_pr)
    print(f"\nthickness by blob size ({len(rows_gt)} GT blobs, "
          f"{len(rows_pr)} predicted)")
    print(f"  {'size':8s} {'n GT':>6s} {'thick GT':>9s} {'n pred':>7s} "
          f"{'thick pred':>11s} {'hole GT':>8s} {'hole pr':>8s}")
    for bn in M.SIZE_NAMES:
        g, p = res["thickness_gt"][bn], res["thickness_pred"][bn]
        print(f"  {bn:8s} {g['n']:6d} "
              f"{g.get('thickness', float('nan')):9.2f} {p['n']:7d} "
              f"{p.get('thickness', float('nan')):11.2f} "
              f"{g.get('hole_rate', float('nan')):8.1%} "
              f"{p.get('hole_rate', float('nan')):8.1%}")

    # 2b) the quantity criterion 3 is actually judged on: thickness CHANGE,
    #     ground truth -> GateNet output, per category and size bucket
    rows = paired_blob_rows(gt, pred, size, blank)
    res["thickness_change"] = M.thickness_change_table(
        rows, cats=["A_far", "B_clipped"])
    res["thickness_change_pooled"] = M.pooled_thickness_change(rows)
    print(f"\nthickness CHANGE, ground truth -> GateNet ({len(rows)} GT blobs)")
    print(f"  {'cat':11s} {'size':7s} {'n':>5s} {'in':>6s} {'out':>6s} "
          f"{'ratio(mean/mean)':>17s} {'ratio(survivors)':>17s}")
    for cat in ("A_far", "B_clipped"):
        for bn in M.SIZE_NAMES:
            d = res["thickness_change"][cat][bn]
            if not d["n"]:
                continue
            mor = d["mean_of_ratios"]
            print(f"  {cat:11s} {bn:7s} {d['n']:5d} {d['thick_in']:6.2f} "
                  f"{d['thick_out']:6.2f} {d['ratio_of_means']:17.3f} "
                  f"{(f'{mor:.3f}' if mor is not None else '-'):>17s}")
    p = res["thickness_change_pooled"]
    print(f"  {'POOLED':11s} {'all':7s} {p['n']:5d} {p['thick_in']:6.2f} "
          f"{p['thick_out']:6.2f} {p['ratio_of_means']:17.3f} "
          f"{p['mean_of_ratios']:17.3f}")

    # 3) false positives == the baseline for the generator's fake blobs
    res["fake_blobs"] = M.fake_blobs(gt, pred, size, blank)
    f = res["fake_blobs"]
    print(f"\nfalse positives (predicted components overlapping no GT)")
    print(f"  per frame {f['per_frame_mean']:.3f}  total {f['total']}  "
          f"p50 {f['extent_p50'] or 0:.1f}px  <=3px {(f['frac_le_3px'] or 0):.1%}  "
          f"at edge {(f['frac_touching_edge'] or 0):.1%}")
    if null_fp:
        res["fake_blobs_gate_free_frames"] = {
            "n_frames": len(null_fp),
            "per_frame_mean": float(np.mean(null_fp)),
            "frac_frames_clean": float(np.mean(np.asarray(null_fp) == 0))}
        n = res["fake_blobs_gate_free_frames"]
        print(f"  on the {n['n_frames']} gate-free frames: "
              f"{n['per_frame_mean']:.3f} per frame, "
              f"{n['frac_frames_clean']:.0%} completely clean")

    # 4) domain shape
    res["shape_gt"] = M.frame_shape_stats(gt)
    res["shape_pred"] = M.frame_shape_stats(pred)
    print(f"\n  {'':14s} {'pixel ratio':>12s} {'blobs/frame':>12s} {'1-blob':>8s}")
    for nm, k in (("ground truth", "shape_gt"), ("GateNet", "shape_pred")):
        s = res[k]
        print(f"  {nm:14s} {s['pixel_ratio']:12.4f} "
              f"{s['blobs_per_frame']:12.2f} {s['one_blob_frac']:8.1%}")

    # 5) per clip -- are the errors concentrated in the hard footage?
    res["per_clip"] = {}
    print(f"\nper clip")
    print(f"  {'clip':8s} {'frames':>7s} {'blobs':>6s} {'IoU':>7s} "
          f"{'IoU 1px':>8s} {'recall':>7s} {'fake/fr':>8s} "
          f"{'thick ratio':>12s} {'deleted':>8s}")
    for c in sorted(set(clips.tolist())):
        m = clips == c
        g_, p_ = gt[m], pred[m]
        jj = M.iou(g_, p_)
        tt = M.tolerant(g_, p_, 1)
        rr = paired_blob_rows(g_, p_, size, blank)
        pc = M.pooled_thickness_change(rr)
        fk = M.fake_blobs(g_, p_, size, blank)
        deleted = float(1 - np.mean([r["survive"] for r in rr])) if rr else float("nan")
        res["per_clip"][c] = {
            "n_frames": int(m.sum()), "n_blobs": len(rr),
            "geometry_iou": float(jj.mean()), "geometry_tol1": tt,
            "fake_blobs": fk, "thickness_change": pc,
            "deleted": deleted,
            "pixel_ratio": float((g_.reshape(len(g_), -1) > 0).mean())}
        print(f"  {c:8s} {int(m.sum()):7d} {len(rr):6d} {jj.mean():7.4f} "
              f"{tt['iou_dilated']:8.4f} {tt['recall']:7.4f} "
              f"{fk['per_frame_mean']:8.3f} "
              f"{(pc.get('mean_of_ratios') or float('nan')):12.3f} "
              f"{deleted:7.1%}")

    np.savez_compressed(os.path.join(a.out, "baseline_masks.npz"),
                        gt=gt, pred=pred, name=np.array(names),
                        clip=clips)
    with open(os.path.join(a.out, "baseline.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {a.out}/baseline.json, {a.out}/baseline_masks.npz")


if __name__ == "__main__":
    main()
