#!/usr/bin/env python
"""Render synthetic fisheye views of the gate map, with CVAT-format labels.

PURPOSE: end-to-end pipeline validation only. These images are NOT a training
set -- the renderer is a flat-shaded toy and a model trained on it will not
transfer to real footage.

Outputs into <out>/:
  images/<clip>_<frame>.png   full-resolution renders
  annotations.xml             "CVAT for images 1.1", readable by gnet.cvat_io
  manifest.csv                filename, clip_id, frame_index, note
  poses.json                  ground-truth body/camera pose per frame
  corners.json                ground-truth inner-corner pixels per visible gate

Usage:
  python scripts/make_synthetic.py --out data/synthetic --clips 10 --frames 60
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.camera import FisheyeCamera
from gnet.cvat_io import (LABEL_INNER, LABEL_OUTER, ImageAnnotation, Polygon,
                          write_cvat_xml)
from gnet.geometry import (GateMap, attitude_matrix, invert_transform, load_gate_map,
                           make_transform)

GATE_COLOURS = [(40, 40, 215), (30, 160, 240), (60, 200, 70),
                (210, 170, 40), (200, 60, 200), (245, 245, 245)]


# --------------------------------------------------------------------------- #
# polygon clipping
# --------------------------------------------------------------------------- #
def clip_near_plane(poly: np.ndarray, znear: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a closed 3D polygon against z >= znear."""
    n = len(poly)
    if n == 0:
        return poly
    out = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = a[2] - znear, b[2] - znear
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            out.append(a + (b - a) * (da / (da - db)))
    return np.asarray(out) if out else np.zeros((0, 3))


def clip_rect(poly: np.ndarray, w: int, h: int) -> np.ndarray:
    """Clip a closed 2D polygon to [0, w-1] x [0, h-1]."""
    def half(p, keep, inter):
        if len(p) == 0:
            return p
        out = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            ka, kb = keep(a), keep(b)
            if ka:
                out.append(a)
            if ka != kb:
                out.append(inter(a, b))
        return np.asarray(out) if out else np.zeros((0, 2))

    def lerp(a, b, t):
        return a + (b - a) * t

    p = np.asarray(poly, dtype=np.float64)
    x1, y1 = float(w - 1), float(h - 1)
    p = half(p, lambda q: q[0] >= 0.0, lambda a, b: lerp(a, b, (0.0 - a[0]) / (b[0] - a[0])))
    p = half(p, lambda q: q[0] <= x1, lambda a, b: lerp(a, b, (x1 - a[0]) / (b[0] - a[0])))
    p = half(p, lambda q: q[1] >= 0.0, lambda a, b: lerp(a, b, (0.0 - a[1]) / (b[1] - a[1])))
    p = half(p, lambda q: q[1] <= y1, lambda a, b: lerp(a, b, (y1 - a[1]) / (b[1] - a[1])))
    return p


def project_polygon(poly3d_world: np.ndarray, cam: FisheyeCamera, T_cw: np.ndarray,
                    znear: float) -> np.ndarray:
    """World polygon -> image polygon (near-clipped, not rect-clipped). Mx2."""
    pc = (T_cw[:3, :3] @ poly3d_world.T).T + T_cw[:3, 3]
    pc = clip_near_plane(pc, znear)
    if len(pc) < 3:
        return np.zeros((0, 2))
    uv, _ = cam.project_cam(pc)
    return uv


def simplify_if_flat(dense: np.ndarray, quad: np.ndarray, tol: float) -> np.ndarray | None:
    """Return `quad` if the dense outline never deviates from it by more than `tol` px.

    Distant gates project to near-straight edges, so a human would label them
    with 4 clicks. Near gates bow visibly under the fisheye and need the dense
    outline. Reproducing both cases keeps the 4-point corner path in the loader
    exercised.
    """
    if len(dense) < 4 or len(quad) != 4:
        return None
    worst = 0.0
    for p in dense:
        d = min(_point_segment_dist(p, quad[i], quad[(i + 1) % 4]) for i in range(4))
        worst = max(worst, d)
    return quad if worst <= tol else None


def _point_segment_dist(p, a, b) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float((p - a) @ ab) / denom))
    return float(np.linalg.norm(p - (a + t * ab)))


# --------------------------------------------------------------------------- #
# background / room
# --------------------------------------------------------------------------- #
def make_background(w: int, h: int, rng: random.Random) -> np.ndarray:
    kind = rng.choice(["solid", "noise", "texture", "gradient"])
    if kind == "solid":
        c = np.array([rng.randint(30, 210) for _ in range(3)], np.float32)
        img = np.ones((h, w, 3), np.float32) * c
    elif kind == "noise":
        base = np.array([rng.randint(40, 180) for _ in range(3)], np.float32)
        img = base + np.random.normal(0, rng.uniform(8, 35), (h, w, 3)).astype(np.float32)
    elif kind == "gradient":
        c0 = np.array([rng.randint(20, 120) for _ in range(3)], np.float32)
        c1 = np.array([rng.randint(100, 230) for _ in range(3)], np.float32)
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        if rng.random() < 0.5:
            t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        img = c0 * (1 - t) + c1 * t
        img = np.broadcast_to(img, (h, w, 3)).copy()
    else:  # coarse blobby texture
        small = np.random.rand(rng.randint(4, 16), rng.randint(4, 16), 3).astype(np.float32)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        lo, hi = rng.randint(20, 90), rng.randint(120, 235)
        img = lo + img * (hi - lo)
    return np.clip(img, 0, 255)


def room_faces(gmap: GateMap) -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    """Room box as 6 quads with flat shades, giving the renders a horizon."""
    (x0, x1), (y0, y1) = gmap.room.x_range, gmap.room.y_range
    z0, z1 = 0.0, gmap.room.height
    f = [
        (np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]), (95, 95, 100)),
        (np.array([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]), (205, 205, 200)),
        (np.array([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]]), (150, 145, 135)),
        (np.array([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]), (140, 140, 150)),
        (np.array([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]), (160, 155, 145)),
        (np.array([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]), (130, 150, 160)),
    ]
    return f


def subdivide_quad(q: np.ndarray, n: int) -> list[np.ndarray]:
    """Split a 3D quad into n x n sub-quads so fisheye curvature is resolved."""
    a, b, c, d = q
    out = []
    for i in range(n):
        for j in range(n):
            u0, u1 = i / n, (i + 1) / n
            v0, v1 = j / n, (j + 1) / n

            def P(u, v):
                top = a + (b - a) * u
                bot = d + (c - d) * u
                return top + (bot - top) * v
            out.append(np.stack([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)]))
    return out


# --------------------------------------------------------------------------- #
# frame rendering
# --------------------------------------------------------------------------- #
def render_frame(gmap: GateMap, cam: FisheyeCamera, T_world_from_body: np.ndarray,
                 rng: random.Random, gate_colours: dict[int, tuple[int, int, int]],
                 subdiv: int = 48, znear: float = 0.15, room: bool = True,
                 curve_tol: float = 1.5):
    """Returns (image BGR uint8, polygons list, gt dict)."""
    w, h = cam.width, cam.height
    T_cw = cam.T_cam_from_world(T_world_from_body)
    cam_pos = cam.T_world_from_cam(T_world_from_body)[:3, 3]

    img = make_background(w, h, rng)

    if room:
        draws = []
        for quad, colour in room_faces(gmap):
            for sq in subdivide_quad(quad, 6):
                uv = project_polygon(sq, cam, T_cw, znear)
                if len(uv) < 3:
                    continue
                depth = float(np.linalg.norm(sq.mean(axis=0) - cam_pos))
                jitter = rng.uniform(-10, 10)
                draws.append((depth, uv, tuple(np.clip(np.array(colour) + jitter, 0, 255))))
        draws.sort(key=lambda d: -d[0])
        canvas = img.astype(np.uint8).copy()
        for _, uv, colour in draws:
            cv2.fillPoly(canvas, [np.round(uv).astype(np.int32)],
                         tuple(float(c) for c in colour))
        img = canvas.astype(np.float32)

    img = img.astype(np.uint8)

    # gates, far to near (painter's algorithm)
    order = sorted(gmap.gates, key=lambda g: -float(np.linalg.norm(g.center - cam_pos)))
    polygons: list[Polygon] = []
    gt_gates: dict[str, dict] = {}

    for g in order:
        dist = float(np.linalg.norm(g.center - cam_pos))
        uv_outer = project_polygon(g.ring_polygon_3d("outer", subdiv), cam, T_cw, znear)
        uv_inner = project_polygon(g.ring_polygon_3d("inner", subdiv), cam, T_cw, znear)
        if len(uv_outer) < 3:
            continue

        ring = np.zeros((h, w), np.uint8)
        cv2.fillPoly(ring, [np.round(uv_outer).astype(np.int32)], 1)
        if len(uv_inner) >= 3:
            hole = np.zeros((h, w), np.uint8)
            cv2.fillPoly(hole, [np.round(uv_inner).astype(np.int32)], 1)
            ring = ring & (1 - hole)
        if ring.sum() == 0:
            continue
        img[ring > 0] = gate_colours[g.id]

        # ---- labels: visible part only, rect-clipped ----
        vis_outer = clip_rect(uv_outer, w, h)
        vis_inner = clip_rect(uv_inner, w, h) if len(uv_inner) >= 3 else np.zeros((0, 2))
        if len(vis_outer) < 3:
            continue

        corners_px, corners_valid = cam.project_world(g.corners_3d("inner"), T_cw)
        all_corners_in = bool(corners_valid.all() and cam.in_image(corners_px).all())

        out_quad, _ = cam.project_world(g.corners_3d("outer"), T_cw)
        simple_outer = (simplify_if_flat(uv_outer, out_quad, curve_tol)
                        if len(vis_outer) == len(uv_outer) or _is_full(uv_outer, w, h) else None)
        simple_inner = (simplify_if_flat(uv_inner, corners_px, curve_tol)
                        if all_corners_in else None)

        polygons.append(Polygon(LABEL_OUTER, g.id,
                                simple_outer if simple_outer is not None else vis_outer))
        if len(vis_inner) >= 3:
            polygons.append(Polygon(LABEL_INNER, g.id,
                                    simple_inner if simple_inner is not None else vis_inner))

        gt_gates[str(g.id)] = {
            "distance_m": dist,
            "ring_px": int(ring.sum()),
            "all_inner_corners_in_image": all_corners_in,
            "inner_corners_px": corners_px.tolist(),
            "camera_behind_gate": bool(np.dot(cam_pos - g.center, g.normal) > 0),
        }

    # sensor-ish degradation
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.1))
    img = np.clip(img.astype(np.float32)
                  + np.random.normal(0, rng.uniform(1.5, 7.0), img.shape), 0, 255).astype(np.uint8)
    return img, polygons, gt_gates


def _is_full(uv: np.ndarray, w: int, h: int) -> bool:
    return bool((uv[:, 0] >= 0).all() and (uv[:, 0] <= w - 1).all()
                and (uv[:, 1] >= 0).all() and (uv[:, 1] <= h - 1).all())


# --------------------------------------------------------------------------- #
# trajectories
# --------------------------------------------------------------------------- #
PITCH_UP_RANGE_DEG = (-30.0, 10.0)


def sample_pose(gmap: GateMap, rng: random.Random, target_gate,
                mount_pitch_up_deg: float = 40.0, yaw_noise_deg: float = 25.0,
                pitch_noise_deg: float = 12.0):
    """Returns (position, (roll, pitch_up, yaw)) with pitch_up NOSE-UP positive.

    When a target gate is given, attitude is chosen so the optical axis points
    near it: the camera already sits `mount_pitch_up_deg` above the body axis,
    so the body must pitch DOWN by that much to look level. Without this the
    40 deg mount makes most frames stare at the ceiling and barely any gate is
    visible.
    """
    (x0, x1), (y0, y1) = gmap.room.x_range, gmap.room.y_range
    m = 0.6
    pos = np.array([rng.uniform(x0 + m, x1 - m), rng.uniform(y0 + m, y1 - m),
                    rng.uniform(0.5, 2.5)])
    lo, hi = PITCH_UP_RANGE_DEG
    if target_gate is not None:
        d = target_gate.center - pos
        yaw = math.atan2(d[1], d[0]) + math.radians(rng.uniform(-yaw_noise_deg, yaw_noise_deg))
        elev = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        pitch_up = elev - mount_pitch_up_deg + rng.uniform(-pitch_noise_deg, pitch_noise_deg)
        pitch_up = float(np.clip(pitch_up, lo, hi))
    else:
        yaw = rng.uniform(-math.pi, math.pi)
        pitch_up = rng.uniform(lo, hi)
    roll = math.radians(rng.uniform(-30.0, 30.0))
    return pos, np.array([roll, math.radians(pitch_up), yaw])


def smooth_trajectory(gmap: GateMap, n: int, rng: random.Random,
                      mount_pitch_up_deg: float = 40.0):
    """Catmull-Rom-ish interpolation between random keyposes, so a clip looks
    like continuous footage rather than independent samples."""
    n_key = max(2, n // 12 + 2)
    gates = list(gmap.gates)
    keys = []
    for _ in range(n_key):
        tg = rng.choice(gates) if rng.random() < 0.85 else None
        keys.append(sample_pose(gmap, rng, tg, mount_pitch_up_deg))
    out = []
    for i in range(n):
        t = i / max(1, n - 1) * (n_key - 1)
        k = min(int(t), n_key - 2)
        f = t - k
        f = f * f * (3 - 2 * f)  # smoothstep
        p0, r0 = keys[k]
        p1, r1 = keys[k + 1]
        pos = p0 * (1 - f) + p1 * f
        dyaw = (r1[2] - r0[2] + math.pi) % (2 * math.pi) - math.pi
        rpy = np.array([r0[0] * (1 - f) + r1[0] * f,
                        r0[1] * (1 - f) + r1[1] * f,
                        r0[2] + dyaw * f])
        pos = pos + np.random.normal(0, 0.02, 3)
        rpy = rpy + np.random.normal(0, math.radians(0.8), 3)
        rpy[1] = float(np.clip(rpy[1], math.radians(PITCH_UP_RANGE_DEG[0]),
                               math.radians(PITCH_UP_RANGE_DEG[1])))
        pos[2] = float(np.clip(pos[2], 0.4, 2.7))
        out.append((pos, rpy))
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-map", default="config/gate_map.yaml")
    ap.add_argument("--camera", default="config/camera_placeholder.yaml")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--frames", type=int, default=60, help="frames per clip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subdiv", type=int, default=48,
                    help="segments per gate edge; fisheye edges are curved")
    ap.add_argument("--curve-tol", type=float, default=1.5,
                    help="px; below this deviation a gate is labelled with 4 points only")
    ap.add_argument("--no-room", action="store_true", help="plain background, no room box")
    args = ap.parse_args()

    gmap = load_gate_map(args.gate_map)
    cam = FisheyeCamera.from_yaml(args.camera)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    anns: list[ImageAnnotation] = []
    manifest_rows = []
    poses: dict[str, dict] = {}
    corners: dict[str, dict] = {}

    for ci in range(args.clips):
        clip_id = f"syn{ci:02d}"
        gate_colours = {g.id: rng.choice(GATE_COLOURS) for g in gmap.gates}
        if rng.random() < 0.6:  # often all gates share one colour, as in reality
            c = rng.choice(GATE_COLOURS)
            gate_colours = {g.id: c for g in gmap.gates}
        traj = smooth_trajectory(gmap, args.frames, rng, cam.mount_pitch_up_deg)

        for fi, (pos, rpy) in enumerate(traj):
            name = f"{clip_id}_{fi:04d}.png"
            R = attitude_matrix(*rpy)
            T_wb = make_transform(R, pos)
            img, polys, gt_gates = render_frame(
                gmap, cam, T_wb, rng, gate_colours, subdiv=args.subdiv,
                room=not args.no_room, curve_tol=args.curve_tol)
            cv2.imwrite(os.path.join(img_dir, name), img)

            ann = ImageAnnotation(name=name, width=cam.width, height=cam.height,
                                  polygons=polys, frame_id=len(anns))
            anns.append(ann)
            manifest_rows.append({"filename": name, "clip_id": clip_id,
                                  "frame_index": fi, "note": "synthetic"})
            T_wc = cam.T_world_from_cam(T_wb)
            poses[name] = {
                "clip_id": clip_id,
                "body_position_m": pos.tolist(),
                "body_roll_pitchup_yaw_rad": rpy.tolist(),
                "T_world_from_body": T_wb.tolist(),
                "T_world_from_cam": T_wc.tolist(),
                "gates": gt_gates,
            }
            corners[name] = {gid: v["inner_corners_px"] for gid, v in gt_gates.items()
                             if v["all_inner_corners_in_image"]}
        print(f"[{ci + 1}/{args.clips}] {clip_id}: {args.frames} frames", flush=True)

    write_cvat_xml(os.path.join(args.out, "annotations.xml"), anns, task_name="gatenet-synthetic")
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["filename", "clip_id", "frame_index", "note"])
        wr.writeheader()
        wr.writerows(manifest_rows)
    with open(os.path.join(args.out, "poses.json"), "w") as f:
        json.dump(poses, f)
    with open(os.path.join(args.out, "corners.json"), "w") as f:
        json.dump(corners, f)

    n = len(anns)
    n_lab = sum(1 for a in anns if a.polygons)
    print(f"\nwrote {n} frames to {img_dir}")
    print(f"frames with at least one gate labelled: {n_lab} ({100 * n_lab / max(1, n):.1f}%)")
    print(f"annotations: {os.path.join(args.out, 'annotations.xml')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
