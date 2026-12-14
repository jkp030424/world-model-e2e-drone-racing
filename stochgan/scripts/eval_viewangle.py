"""Are the solid small sim blobs the ones seen from the side?

Check B fails at 8-23 px because sim blobs there are filled while the real ones
still have an opening. The obvious suspect is viewing angle: a gate seen edge-on
projects its opening to a sliver that closes at 64x64.

ANSWER: no. Solid blobs sit at a median 29.6 deg, the same as every blob in the
window, and the hole rate is HIGHEST face-on. What they actually are is gates
clipped by the frame -- 91.7% of them touch the live image edge, against 53.4%
on the real side. They are pieces of a near gate running off the narrow 63 deg
frame, not distant gates, and a clipped piece is solid because it is no longer
a ring. The `clipped` column is the one that carries the finding.

angle = angle between the camera->gate-centre direction and the gate normal,
folded to [0, 90]: 0 deg is face-on, 90 deg is edge-on.

Blobs are assigned to gates by re-rendering each gate ALONE through the same
pipeline (rolling shutter and letterbox included) and taking the gate whose
own mask overlaps the blob most. That is exact where a projection-and-nearest-
centre heuristic would mis-assign fragments and overlapping gates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "render_v1"))
sys.path.insert(0, ROOT)

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402
import camera_cfg                                             # noqa: E402
from render_api import track_team44up, camera_position        # noqa: E402
from skydreamer_render import augment                         # noqa: E402
from skydreamer_render.render import (camera_rotation, fov_valid,  # noqa: E402
                                      render_mask)

ANGLE_EDGES = [0, 30, 45, 60, 75, 90.01]


def blob_shape(comp: np.ndarray) -> dict:
    cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {}
    hole = any(hier[0][j][3] != -1 and cv2.contourArea(cnts[j]) >= 1
               for j in range(len(cnts)))
    area = int(comp.sum())
    # fill = how much of the silhouette is actually ink. Measured by filling the
    # outer contour and counting PIXELS, not by contourArea on a convex hull --
    # on a thin ring the hull polygon's area undercounts the pixels it covers
    # and the ratio comes out above 1, which is meaningless.
    sil = np.zeros_like(comp)
    cv2.drawContours(sil, [cnts[0]], -1, 1, cv2.FILLED)
    sil_px = int(sil.sum())
    dt = cv2.distanceTransform(cv2.copyMakeBorder(comp, 1, 1, 1, 1,
                                                  cv2.BORDER_CONSTANT, value=0),
                               cv2.DIST_L2, 5)
    return {"hole": float(hole), "fill": area / sil_px if sil_px else 1.0,
            "thickness": 2.0 * float(dt.max()), "area": area}


def view_angles(p_cam: np.ndarray, track) -> np.ndarray:
    """(frames, gates) degrees between camera->gate and the gate normal."""
    n = np.stack([np.cos(track.yaw), np.sin(track.yaw),
                  np.zeros_like(track.yaw)], -1)               # (G, 3)
    d = np.asarray(track.pos)[None] - p_cam[:, None]           # (F, G, 3)
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    cos = np.abs(np.einsum("fgi,gi->fg", d, np.asarray(n)))
    return np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/sim_v1_t40/sim_masks.npz")
    ap.add_argument("--states", default=os.path.join(
        ROOT, "handoff/data/flight_states_7k2.78M_team44up.npz"))
    ap.add_argument("--gen", default="out/eval_v1/gen_masks.npz")
    ap.add_argument("--lo", type=int, default=8, help="blob extent window, low")
    ap.add_argument("--hi", type=int, default=23, help="blob extent window, high")
    ap.add_argument("--examples", type=int, default=16)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--out", default="out/report_v1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    z = np.load(a.sim)
    masks, idx, c_e, rs = z["masks"], z["state_index"], z["c_e"], z["rs_s"]
    st = np.load(a.states)
    p, q, w = st["p"][idx], st["q"][idx], st["omega_b"][idx]
    track = track_team44up()
    size, fov = camera_cfg.IMAGE_SIZE, camera_cfg.FOV_DEG
    fv = np.asarray(fov_valid(size, size, fov))

    p_cam = np.asarray(jax.vmap(camera_position)(jnp.asarray(p), jnp.asarray(q)))
    ang = view_angles(p_cam, track)                            # (F, G)

    # one gate at a time, same pipeline as the dataset
    def one_gate(pc, qq, ww, ce, s, tr):
        m = render_mask(pc, qq, ce, tr, size, size, 0.0)
        return augment.apply(m, ww, ce, s, jnp.array(False))
    batched = jax.jit(jax.vmap(one_gate, in_axes=(0, 0, 0, 0, 0, None)))

    G = track.pos.shape[0]
    per_gate = np.zeros((G, len(masks), size, size), np.uint8)
    for g in range(G):
        vis = np.zeros(G, bool)
        vis[g] = True
        tr = track._replace(visible=jnp.asarray(vis))
        out = []
        for s in range(0, len(masks), a.batch):
            sl = slice(s, s + a.batch)
            out.append(np.asarray(batched(jnp.asarray(p_cam[sl]), jnp.asarray(q[sl]),
                                          jnp.asarray(w[sl]), jnp.asarray(c_e[sl]),
                                          jnp.asarray(rs[sl]), tr)))
        per_gate[g] = ((np.concatenate(out) * fv) > 0.5).astype(np.uint8)
    print(f"rendered {G} single-gate passes over {len(masks)} frames")

    rows = []
    for i, m in enumerate(masks):
        b = (m > 0).astype(np.uint8)
        n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(b, 8)
        for k in range(1, n_lab):
            x, y, bw, bh, area = stt[k]
            ext = max(bw, bh)
            if not (a.lo <= ext <= a.hi):
                continue
            comp = (lab == k).astype(np.uint8)
            ov = [int((comp & per_gate[g][i]).sum()) for g in range(G)]
            gi = int(np.argmax(ov))
            if ov[gi] == 0:
                continue                      # blob no single gate claims
            sh = blob_shape(comp)
            if sh:
                edge = bool(x == 0 or y <= camera_cfg.BLANK_ROWS
                            or x + bw == size or y + bh >= size - camera_cfg.BLANK_ROWS)
                rows.append((ang[i, gi], sh["hole"], sh["fill"], ext, i, k, gi,
                             float(edge)))

    r = np.array([x[:4] + (x[7],) for x in rows], float)
    print(f"\n{len(r)} sim blobs with extent {a.lo}-{a.hi} px, assigned to a gate")
    print(f"\n{'view angle':14s} {'n':>6s} {'hole rate':>10s} {'fill':>8s} "
          f"{'extent p50':>11s} {'clipped':>9s}")
    buckets = []
    for lo, hi in zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:]):
        s = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        name = f"{lo:.0f}-{min(hi, 90):.0f} deg"
        if len(s):
            print(f"{name:14s} {len(s):6d} {s[:, 1].mean():9.1%} {s[:, 2].mean():8.3f} "
                  f"{np.median(s[:, 3]):11.0f} {s[:, 4].mean():8.1%}")
        buckets.append({"angle": name, "n": int(len(s)),
                        "hole_rate": float(s[:, 1].mean()) if len(s) else None,
                        "fill": float(s[:, 2].mean()) if len(s) else None,
                        "clipped": float(s[:, 4].mean()) if len(s) else None})
    print(f"{'all':14s} {len(r):6d} {r[:, 1].mean():9.1%} {r[:, 2].mean():8.3f} "
          f"{np.median(r[:, 3]):11.0f} {r[:, 4].mean():8.1%}")

    solid = r[r[:, 1] == 0]
    print(f"\nof the {len(solid)} SOLID (no hole) blobs in this window, "
          f"{(solid[:, 0] >= 60).mean():.1%} are at >= 60 deg; "
          f"median angle {np.median(solid[:, 0]):.1f} deg "
          f"(all blobs: {np.median(r[:, 0]):.1f} deg)")

    res = {"window": [a.lo, a.hi], "n": int(len(r)), "buckets": buckets,
           "solid_frac_ge60": float((solid[:, 0] >= 60).mean()) if len(solid) else None,
           "solid_median_angle": float(np.median(solid[:, 0])) if len(solid) else None,
           "all_median_angle": float(np.median(r[:, 0]))}

    # ---- examples: solid, small, side-on, and what G does to them ----
    if os.path.exists(a.gen):
        gen = np.load(a.gen)["masks"]
        # Stratify over angle so the sheet shows what solid small blobs really
        # look like. Taking the 16 most side-on would suggest side-on views are
        # the cause, which the table above says they are not.
        cand = [x for x in rows if x[1] == 0.0]
        by_bucket: dict[str, list] = {}
        for x in cand:
            for lo, hi in zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:]):
                if lo <= x[0] < hi:
                    by_bucket.setdefault(f"{lo:.0f}-{min(hi, 90):.0f}", []).append(x)
                    break
        rng = np.random.default_rng(5)
        for v in by_bucket.values():
            rng.shuffle(v)
        seen, pick, keys = set(), [], sorted(by_bucket, key=lambda k: float(k.split("-")[0]))
        while len(pick) < a.examples and any(by_bucket[k] for k in keys):
            for k in keys:
                if not by_bucket[k] or len(pick) >= a.examples:
                    continue
                x = by_bucket[k].pop()
                if x[4] in seen:               # at most one blob per frame
                    continue
                seen.add(x[4])
                pick.append(x)
        pick.sort(key=lambda x: x[0])
        tiles = []
        for angle, _, fill, ext, fi, _, _, edge in pick:
            sm = (masks[fi] > 0).astype(np.uint8) * 255
            gm = (gen[fi] > 0).astype(np.uint8) * 255
            pair = []
            tag = f"{angle:.0f}deg {'clip' if edge else 'whole'} {ext:.0f}px"
            for img, lab in ((sm, tag), (gm, "G")):
                t = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                t = cv2.resize(t, (img.shape[1] * 3, img.shape[0] * 3),
                               interpolation=cv2.INTER_NEAREST)
                cv2.putText(t, lab, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 220, 220), 1, cv2.LINE_AA)
                pair.append(t)
            tiles.append(cv2.copyMakeBorder(np.concatenate(pair, 1), 2, 2, 2, 2,
                                            cv2.BORDER_CONSTANT, value=(70, 70, 70)))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i + 4], 1)
                                for i in range(0, len(tiles), 4)], 0)
        path = os.path.join(a.out, "solid_small_examples.png")
        cv2.imwrite(path, sheet)
        print(f"\n{len(pick)} solid small-blob examples (stratified by angle) -> {path}")
        res["examples"] = [{"frame": int(x[4]), "angle": float(x[0]),
                            "extent": int(x[3])} for x in pick]
    else:
        print(f"\n{a.gen} not found -- re-run after eval_v0.py writes it "
              f"to add the G-output examples")

    with open(os.path.join(a.out, "viewangle.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
