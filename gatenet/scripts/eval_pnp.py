#!/usr/bin/env python
"""Postprocess + PnP accuracy against ground-truth poses (synthetic only).

Reports, per distance bin: corner pixel error, PnP position/rotation error,
gate-ID match accuracy (with G2/G3 broken out separately), and the rate at which
a detected hole yields no quadrilateral.

`--source gt` runs the same chain on rasterised ground-truth masks. That isolates
the postprocessing/PnP floor from segmentation quality and is the number to quote
when asking "is the geometry code right".

Usage:
  python scripts/eval_pnp.py --data data/synthetic --ckpt runs/synth10/best.pt
  python scripts/eval_pnp.py --data data/synthetic --source gt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.camera import FisheyeCamera
from gnet.cvat_io import rasterise_mask
from gnet.dataset import (GateMaskDataset, load_annotations, load_manifest, load_poses,
                          split_by_clip)
from gnet.geometry import (attitude_matrix, invert_transform, load_gate_map,
                           make_transform)
from gnet.postprocess import (PostprocessConfig, body_pose_from_cam, estimate_poses,
                              find_hole_quads, pose_error, solve_gate_pnp)

DIST_BINS = [(0.0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 1e9)]


def bin_label(lo: float, hi: float) -> str:
    return f"{lo:.1f}-{hi:.1f}m" if hi < 1e8 else f">{lo:.1f}m"


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def noisy_prior(T_gt: np.ndarray, pos_sigma: float, deg_sigma: float,
                rng: np.random.Generator) -> np.ndarray:
    """A plausible 'previous estimate': GT perturbed by the stated 1-sigma."""
    dp = rng.normal(0.0, pos_sigma, 3)
    drpy = np.radians(rng.normal(0.0, deg_sigma, 3))
    return make_transform(T_gt[:3, :3] @ attitude_matrix(*drpy), T_gt[:3, 3] + dp)


def true_gate_at(centroid_native: np.ndarray, gt_gates: dict,
                 camera: FisheyeCamera, T_wc: np.ndarray, gate_map) -> int | None:
    """Which gate a detected hole really is, from the GT pose projection."""
    best, best_d = None, float("inf")
    for gid in gt_gates:
        g = gate_map.by_id(int(gid))
        uv, ok = camera.project_world(g.center.reshape(1, 3), invert_transform(T_wc))
        if not bool(ok[0]):
            continue
        d = float(np.linalg.norm(uv[0] - centroid_native))
        if d < best_d:
            best, best_d = int(gid), d
    return best if best_d < 160.0 else None


def corner_error_px(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean corner distance under the best of the 8 square-consistent orderings.

    This measures corner LOCALISATION only. Ordering is a separate concern
    handled by order_corners_by_prior, so both the cyclic shift and the mirror
    flip are swept out here -- otherwise a gate seen from behind, where the
    apparent winding reverses, scores a huge error despite perfect corners.
    """
    best = float("inf")
    for flip in (False, True):
        g = gt[::-1] if flip else gt
        for k in range(4):
            d = float(np.linalg.norm(pred - np.roll(g, k, axis=0), axis=1).mean())
            best = min(best, d)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--gate-map", default="config/gate_map.yaml")
    ap.add_argument("--camera", default="config/camera_placeholder.yaml")
    ap.add_argument("--source", default="pred", choices=["pred", "gt"],
                    help="pred = network mask, gt = rasterised label mask")
    ap.add_argument("--ckpt", default=None, help="required for --source pred")
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=360)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--prior", default="noisy", choices=["gt", "noisy", "none"],
                    help="pose prior used for gate-ID matching and corner ordering")
    ap.add_argument("--prior-pos-sigma", type=float, default=0.15, help="metres")
    ap.add_argument("--prior-rot-sigma", type=float, default=3.0, help="degrees")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gate_map = load_gate_map(args.gate_map)
    camera = FisheyeCamera.from_yaml(args.camera)
    cfg = PostprocessConfig(threshold=args.threshold)

    anns = load_annotations(os.path.join(args.data, "annotations.xml"))
    manifest = load_manifest(os.path.join(args.data, "manifest.csv"))
    poses = load_poses(os.path.join(args.data, "poses.json"))
    if not poses:
        print("no poses.json -> nothing to compare PnP against", file=sys.stderr)
        return 1
    train_anns, val_anns = split_by_clip(anns, manifest, args.val_fraction, args.seed)
    use = {"val": val_anns, "train": train_anns, "all": anns}[args.split]

    size = (args.width, args.height)
    model = None
    if args.source == "pred":
        if not args.ckpt:
            print("--source pred needs --ckpt", file=sys.stderr)
            return 1
        from models.gatenet import build_model
        ckpt = torch.load(args.ckpt, map_location="cpu")
        size = tuple(ckpt.get("size", size))
        model = build_model(width_factor=ckpt.get("width_factor", 4.0))
        model.load_state_dict(ckpt["model"])
        device = torch.device(args.device if (args.device != "mps"
                                              or torch.backends.mps.is_available()) else "cpu")
        model.to(device).eval()
        ds = GateMaskDataset(os.path.join(args.data, "images"), use, size, None,
                             manifest, seed=args.seed)

    rng = np.random.default_rng(args.seed)
    rows = []
    n_frames = n_holes = n_no_corners = n_no_corners_clipped = 0
    n_matched = n_match_correct = 0
    n_g23 = n_g23_correct = 0

    for i, ann in enumerate(use):
        pose = poses.get(ann.name)
        if pose is None:
            continue
        T_wb_gt = np.asarray(pose["T_world_from_body"], dtype=np.float64)
        T_wc_gt = np.asarray(pose["T_world_from_cam"], dtype=np.float64)
        gt_gates = pose.get("gates", {})

        if args.source == "pred":
            x, _, _ = ds[i]
            with torch.no_grad():
                mask = model.predict(x[None].to(next(model.parameters()).device))
            mask = mask[0, 0].cpu().numpy()
        else:
            mask = rasterise_mask(ann, out_size=size, supersample=2)

        if args.prior == "gt":
            prior = T_wb_gt
        elif args.prior == "noisy":
            prior = noisy_prior(T_wb_gt, args.prior_pos_sigma, args.prior_rot_sigma, rng)
        else:
            prior = None

        n_frames += 1
        mh, mw = mask.shape[:2]
        sx, sy = camera.width / mw, camera.height / mh

        if prior is not None:
            dets = estimate_poses(mask, gate_map, camera, prior, cfg)
        else:
            # Without a prior there is nothing to assign gate IDs from, so feed
            # the TRUE id and let solve_gate_pnp's order search run. That is an
            # oracle measurement of the cold-start fallback alone, not of the
            # pipeline -- gate-ID accuracy is meaningless here and is skipped.
            dets = find_hole_quads(mask, cfg)
            for d in dets:
                if d.corners is None:
                    continue
                d.gate_id = true_gate_at(d.centroid * np.array([sx, sy]), gt_gates,
                                         camera, T_wc_gt, gate_map)
                if d.gate_id is None:
                    d.rejected = "unmatched"
                    continue
                T, err = solve_gate_pnp(d.corners * np.array([sx, sy]),
                                        gate_map.by_id(d.gate_id), camera,
                                        search_orders=True, room=gate_map.room)
                if T is None:
                    d.rejected = "pnp_failed"
                else:
                    d.T_world_from_cam, d.reproj_px = T, err

        for d in dets:
            n_holes += 1
            if d.corners is None:
                n_no_corners += 1
                n_no_corners_clipped += int(d.touches_border)
                continue
            centroid_native = d.centroid * np.array([sx, sy])
            truth = true_gate_at(centroid_native, gt_gates, camera, T_wc_gt, gate_map)
            if prior is not None and d.gate_id is not None and truth is not None:
                n_matched += 1
                ok = d.gate_id == truth
                n_match_correct += int(ok)
                if truth in (2, 3):
                    n_g23 += 1
                    n_g23_correct += int(ok)

            if d.T_world_from_cam is None or d.rejected:
                rows.append({"name": ann.name, "gate_id": d.gate_id, "true_gate": truth,
                             "rejected": d.rejected or "no_pose",
                             "distance_m": gt_gates.get(str(truth), {}).get("distance_m")})
                continue

            T_wb_est = body_pose_from_cam(d.T_world_from_cam, camera)
            pos_err, rot_err = pose_error(T_wb_est, T_wb_gt)
            info = gt_gates.get(str(truth), {}) if truth is not None else {}
            c_err = float("nan")
            gt_corners = info.get("inner_corners_px")
            if gt_corners and info.get("all_inner_corners_in_image"):
                c_err = corner_error_px(d.corners * np.array([sx, sy]),
                                        np.asarray(gt_corners, dtype=np.float64))
            rows.append({
                "name": ann.name, "gate_id": d.gate_id, "true_gate": truth,
                "distance_m": info.get("distance_m"),
                "pos_err_m": pos_err, "rot_err_deg": rot_err,
                "corner_err_px": c_err, "reproj_px": d.reproj_px,
                "touches_border": bool(d.touches_border), "rejected": None,
            })

    solved = [r for r in rows if r.get("rejected") is None]
    report = {
        "source": args.source, "split": args.split, "prior": args.prior,
        "mask_size": list(size), "n_frames": n_frames, "n_holes": n_holes,
        "no_corner_rate": n_no_corners / max(1, n_holes),
        "n_no_corners": n_no_corners,
        "n_no_corners_clipped_by_frame_edge": n_no_corners_clipped,
        "gate_id_accuracy": n_match_correct / max(1, n_matched),
        "n_gate_id_matched": n_matched,
        "g2_g3_accuracy": n_g23_correct / max(1, n_g23), "n_g2_g3": n_g23,
        "n_pnp_solved": len(solved),
        "pos_err_m": stats([r["pos_err_m"] for r in solved]),
        "rot_err_deg": stats([r["rot_err_deg"] for r in solved]),
        "corner_err_px": stats([r["corner_err_px"] for r in solved
                                if r["corner_err_px"] == r["corner_err_px"]]),
        "per_distance_bin": {},
        "rejection_reasons": {},
    }
    for r in rows:
        if r.get("rejected"):
            key = r["rejected"].split("_0")[0]
            report["rejection_reasons"][key] = report["rejection_reasons"].get(key, 0) + 1

    print(f"source={args.source}  split={args.split}  prior={args.prior}  "
          f"mask {size[0]}x{size[1]}")
    print(f"frames {n_frames}   holes {n_holes}   "
          f"no-corner {n_no_corners} ({100 * n_no_corners / max(1, n_holes):.1f}%, "
          f"{n_no_corners_clipped} clipped by the frame edge)")
    print(f"gate-ID accuracy {100 * report['gate_id_accuracy']:.1f}% "
          f"({n_match_correct}/{n_matched})   "
          f"G2/G3 {100 * report['g2_g3_accuracy']:.1f}% ({n_g23_correct}/{n_g23})")
    print(f"PnP solved {len(solved)}/{n_holes}")
    if solved:
        p, q = report["pos_err_m"], report["rot_err_deg"]
        print(f"position  median {100 * p['median']:.2f} cm  mean {100 * p['mean']:.2f}  "
              f"p90 {100 * p['p90']:.2f}  max {100 * p['max']:.2f}")
        print(f"rotation  median {q['median']:.3f} deg  mean {q['mean']:.3f}  "
              f"p90 {q['p90']:.3f}  max {q['max']:.3f}")

    print(f"\n{'bin':<10}{'n':>5}{'corner px':>12}{'pos cm':>10}{'rot deg':>10}")
    for lo, hi in DIST_BINS:
        sel = [r for r in solved if r["distance_m"] is not None and lo <= r["distance_m"] < hi]
        c = stats([r["corner_err_px"] for r in sel if r["corner_err_px"] == r["corner_err_px"]])
        p = stats([r["pos_err_m"] for r in sel])
        q = stats([r["rot_err_deg"] for r in sel])
        report["per_distance_bin"][bin_label(lo, hi)] = {
            "corner_err_px": c, "pos_err_m": p, "rot_err_deg": q}
        if sel:
            print(f"{bin_label(lo, hi):<10}{len(sel):>5}"
                  f"{c.get('median', float('nan')):>12.2f}"
                  f"{100 * p['median']:>10.2f}{q['median']:>10.3f}")
    if report["rejection_reasons"]:
        print("\nrejections:", ", ".join(f"{k}={v}" for k, v in
                                         sorted(report["rejection_reasons"].items())))

    out_dir = args.out or os.path.join(args.data, f"pnp_eval_{args.source}_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "pnp_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, "pnp_per_detection.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {out_dir}/pnp_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
