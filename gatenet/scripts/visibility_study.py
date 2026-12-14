#!/usr/bin/env python
"""How often do all 4 inner corners of a gate fall inside the frame?

This matters because the PnP path needs four corners, and the camera is mounted
40 deg upward: at level attitude a nearby gate has its bottom edge pushed below
the sensor, so "gate visible" and "gate usable for PnP" are very different
things. The study sweeps camera positions over the room and reports, per
distance bin, the fraction of gate sightings where every inner corner is in the
image.

Usage:
  python scripts/visibility_study.py --samples 20000
  python scripts/visibility_study.py --pitch-up 0 --pitch-up -20 --roll 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.camera import FisheyeCamera
from gnet.geometry import attitude_matrix, load_gate_map, make_transform

DIST_EDGES = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 12.0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-map", default="config/gate_map.yaml")
    ap.add_argument("--camera", default="config/camera_placeholder.yaml")
    ap.add_argument("--samples", type=int, default=5000, help="camera poses to draw")
    ap.add_argument("--pitch-up", type=float, action="append", default=None,
                    help="body pitch (nose-up positive, deg); repeatable. default 0")
    ap.add_argument("--roll", type=float, default=0.0, help="body roll, deg")
    ap.add_argument("--height-range", type=float, nargs=2, default=[0.5, 2.5])
    ap.add_argument("--aim", action="store_true",
                    help="yaw each sample at the gate instead of sampling yaw uniformly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write JSON here")
    args = ap.parse_args()

    pitches = args.pitch_up if args.pitch_up else [0.0]
    gmap = load_gate_map(args.gate_map)
    cam = FisheyeCamera.from_yaml(args.camera)
    rng = np.random.default_rng(args.seed)
    (x0, x1), (y0, y1) = gmap.room.x_range, gmap.room.y_range
    z0, z1 = args.height_range

    print(f"camera {cam.width}x{cam.height}, mount pitch_up {cam.mount_pitch_up_deg} deg, "
          f"roll {args.roll} deg, height {z0}-{z1} m")
    print(f"{args.samples} poses x {len(gmap.gates)} gates per attitude\n")

    report = {"camera": cam.name, "mount_pitch_up_deg": cam.mount_pitch_up_deg,
              "roll_deg": args.roll, "height_range_m": [z0, z1],
              "aim_at_gate": bool(args.aim), "samples": args.samples,
              "distance_edges_m": DIST_EDGES, "by_pitch": {}}

    for pitch_up in pitches:
        pos = np.stack([rng.uniform(x0, x1, args.samples),
                        rng.uniform(y0, y1, args.samples),
                        rng.uniform(z0, z1, args.samples)], axis=1)
        dists, any_vis, all_in, centre_in = [], [], [], []
        for g in gmap.gates:
            d = g.center - pos
            if args.aim:
                yaws = np.arctan2(d[:, 1], d[:, 0])
            else:
                yaws = rng.uniform(-math.pi, math.pi, args.samples)
            corners = g.corners_3d("inner")
            for i in range(args.samples):
                T_wb = make_transform(attitude_matrix(math.radians(args.roll),
                                                      math.radians(pitch_up), yaws[i]),
                                      pos[i])
                T_cw = cam.T_cam_from_world(T_wb)
                uv, ok = cam.project_world(corners, T_cw)
                inside = ok & cam.in_image(uv)
                uvc, okc = cam.project_world(g.center.reshape(1, 3), T_cw)
                dists.append(float(np.linalg.norm(d[i])))
                any_vis.append(bool(inside.any()))
                all_in.append(bool(inside.all()))
                centre_in.append(bool(okc[0] and cam.in_image(uvc)[0]))

        dists = np.asarray(dists)
        any_vis = np.asarray(any_vis)
        all_in = np.asarray(all_in)
        centre_in = np.asarray(centre_in)

        rows = []
        print(f"pitch_up = {pitch_up:+.0f} deg  (optical axis "
              f"{pitch_up + cam.mount_pitch_up_deg:+.0f} deg above horizontal)")
        print(f"{'bin':<12}{'sightings':>10}{'centre in':>11}{'any corner':>12}"
              f"{'ALL 4 in':>11}{'all|centre':>12}")
        for lo, hi in zip(DIST_EDGES[:-1], DIST_EDGES[1:]):
            sel = (dists >= lo) & (dists < hi)
            n = int(sel.sum())
            if n == 0:
                continue
            nc = int(centre_in[sel].sum())
            row = {"bin": f"{lo:.1f}-{hi:.1f}m", "n": n,
                   "centre_in_frame": nc / n,
                   "any_corner_in_frame": float(any_vis[sel].mean()),
                   "all_corners_in_frame": float(all_in[sel].mean()),
                   "all_given_centre_in": float(all_in[sel].sum() / nc) if nc else float("nan")}
            rows.append(row)
            print(f"{row['bin']:<12}{n:>10}{100 * row['centre_in_frame']:>10.1f}%"
                  f"{100 * row['any_corner_in_frame']:>11.1f}%"
                  f"{100 * row['all_corners_in_frame']:>10.1f}%"
                  f"{100 * row['all_given_centre_in']:>11.1f}%")
        overall = {"centre_in_frame": float(centre_in.mean()),
                   "any_corner_in_frame": float(any_vis.mean()),
                   "all_corners_in_frame": float(all_in.mean()),
                   "all_given_centre_in": float(all_in.sum() / max(1, centre_in.sum()))}
        print(f"{'overall':<12}{len(dists):>10}{100 * overall['centre_in_frame']:>10.1f}%"
              f"{100 * overall['any_corner_in_frame']:>11.1f}%"
              f"{100 * overall['all_corners_in_frame']:>10.1f}%"
              f"{100 * overall['all_given_centre_in']:>11.1f}%\n")
        report["by_pitch"][f"{pitch_up:+.0f}"] = {"bins": rows, "overall": overall}

    print("'all|centre' is the fraction of gates that are PnP-usable among those "
          "whose centre is in frame -- i.e. how often a visible gate is still "
          "unusable because an edge is cut off.")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
