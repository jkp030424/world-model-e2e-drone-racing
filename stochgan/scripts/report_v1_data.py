"""v1 dataset report + the three go/no-go checks before training.

Checks, any one of which stops the run:
  A  fewer than --min-available real frames survive the new reprojection
  B  some size bucket where sim and real disagree on thickness/extent by more
     than --max-ratio-gap -- that ratio is scale-invariant, so a gap there
     means the two domains still do not agree on what a gate looks like
  C  visual: the reprojection sheet has to be eyeballed (written either way)

Also writes the v0-vs-v1 reprojection comparison, which is the figure that
shows the 2.43x scale error v0 was trained under.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import maskstats, reproject        # noqa: E402

GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"
EXTENT_EDGES = [4, 8, 12, 16, 24, 32, 48, 65]


def blob_rows(masks: np.ndarray) -> np.ndarray:
    """(extent, thickness, area) per blob, pooled over the set."""
    rows = []
    for m in masks:
        for b in maskstats.frame_stats(m)["blobs"]:
            rows.append((b["extent"], b["thickness"], b["area"]))
    return np.array(rows, float) if rows else np.zeros((0, 3))


def ratio_by_bucket(rows: np.ndarray) -> dict:
    out = {}
    for lo, hi in zip(EXTENT_EDGES[:-1], EXTENT_EDGES[1:]):
        s = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
        out[f"{lo}-{hi - 1}"] = {"n": int(len(s)),
                                 "ratio": float((s[:, 1] / s[:, 0]).mean()) if len(s) else None}
    return out


def tile(m: np.ndarray, scale: int = 4, label: str = "") -> np.ndarray:
    g = cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    g = cv2.resize(g, (g.shape[1] * scale, g.shape[0] * scale),
                   interpolation=cv2.INTER_NEAREST)
    if label:
        cv2.putText(g, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(70, 70, 70))


def reproj_compare(npz_v1: str, mask_dir: str, cam_v0: str, cam_v1: str,
                   out_path: str, k: int = 8, seed: int = 3) -> None:
    """original frame | v0 reprojection | v1 reprojection, k rows.

    Same source frame down each row, so the scale error reads directly: the v0
    column treats the lens as 114.6 deg wide when it is 64.0.
    """
    z = np.load(npz_v1)
    clip, fidx = z["clip"], z["frame_index"]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(clip), k, replace=False),
                  key=lambda i: (str(clip[i]), int(fidx[i])))
    r0, r1 = reproject.from_yaml(cam_v0), reproject.from_yaml(cam_v1)

    caps: dict[str, cv2.VideoCapture] = {}
    rows = []
    for i in pick:
        c, fi = str(clip[i]), int(fidx[i])
        if c not in caps:
            caps[c] = cv2.VideoCapture(os.path.join(GATENET, "data/raw", f"{c}.mp4"))
        caps[c].set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = caps[c].read()
        full = cv2.imread(os.path.join(mask_dir, f"{c}_{fi:06d}.png"),
                          cv2.IMREAD_GRAYSCALE) > 127
        if not ok:
            continue
        vis = frame.copy()
        vis[full] = (0.4 * vis[full] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
        vis = cv2.resize(vis, (342, 257))
        cv2.putText(vis, f"{c}_{fi}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)
        vis = cv2.copyMakeBorder(vis, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(70, 70, 70))
        a, b = tile(r0(full), 4, "v0"), tile(r1(full), 4, "v1")
        pad = vis.shape[0] - a.shape[0]
        a = cv2.copyMakeBorder(a, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)
        b = cv2.copyMakeBorder(b, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)
        rows.append(np.concatenate([vis, a, b], 1))
    for cap in caps.values():
        cap.release()
    cv2.imwrite(out_path, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  {out_path}  (original | v0 reproj | v1 reproj, {len(rows)} frames)")


def grid(masks: np.ndarray, k: int = 64, cols: int = 8, scale: int = 3,
         seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(masks), min(k, len(masks)), replace=False)
    tiles = [np.pad(masks[i] * 255, 1, constant_values=90) for i in pick]
    rows = [np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)]
    g = np.concatenate(rows, 0)
    return cv2.resize(g, (g.shape[1] * scale, g.shape[0] * scale),
                      interpolation=cv2.INTER_NEAREST)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-v0", default="out/sim/sim_masks.npz")
    ap.add_argument("--real-v0", default="out/real/real_masks.npz")
    ap.add_argument("--sim-v1", default="out/sim_v1/sim_masks.npz")
    ap.add_argument("--real-v1", default="out/real_v1/real_masks.npz")
    ap.add_argument("--mask-dir", default="out/real/masks_full")
    ap.add_argument("--cam-v0", default="configs/camera_v0.yaml")
    ap.add_argument("--cam-v1", default="configs/camera_v1.yaml")
    ap.add_argument("--out", default="out/report_v1")
    ap.add_argument("--min-available", type=int, default=2000)
    ap.add_argument("--max-ratio-gap", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sets = {k: np.load(p)["masks"] for k, p in
            (("sim_v0", a.sim_v0), ("real_v0", a.real_v0),
             ("sim_v1", a.sim_v1), ("real_v1", a.real_v1))}
    stats = {k: maskstats.summarize(v) for k, v in sets.items()}
    rows = {k: blob_rows(v) for k, v in sets.items()}
    buckets = {k: ratio_by_bucket(v) for k, v in rows.items()}

    print(f"{'metric':22s} {'sim v0':>12s} {'real v0':>12s} "
          f"{'sim v1':>12s} {'real v1':>12s}")
    for key in ("pixel_ratio", "thickness", "thickness_ratio"):
        print(f"{key:22s} " + " ".join(f"{stats[k][key]['mean']:12.4f}" for k in sets))
    print(f"{'blobs/frame':22s} " + " ".join(
        f"{stats[k]['n_blobs']['mean']:12.3f}" for k in sets))
    print(f"{'extent p50 (px)':22s} " + " ".join(
        f"{np.median(rows[k][:, 0]):12.1f}" for k in sets))
    print(f"{'frac blobs <12px':22s} " + " ".join(
        f"{(rows[k][:, 0] < 12).mean():12.1%}" for k in sets))

    print(f"\nthickness / extent by blob size   (gap = |sim - real|)")
    print(f"{'extent(px)':12s} {'sim v0':>8s} {'real v0':>8s} {'gap v0':>8s}   "
          f"{'sim v1':>8s} {'real v1':>8s} {'gap v1':>8s}")
    worst, worst_b = 0.0, None
    for b in buckets["sim_v1"]:
        g0 = g1 = None
        s0, r0_ = buckets["sim_v0"][b]["ratio"], buckets["real_v0"][b]["ratio"]
        s1, r1_ = buckets["sim_v1"][b]["ratio"], buckets["real_v1"][b]["ratio"]
        if s0 is not None and r0_ is not None:
            g0 = abs(s0 - r0_)
        if s1 is not None and r1_ is not None:
            g1 = abs(s1 - r1_)
            # only buckets with enough blobs on both sides can fail the check
            if min(buckets["sim_v1"][b]["n"], buckets["real_v1"][b]["n"]) >= 50:
                if g1 > worst:
                    worst, worst_b = g1, b
        f = lambda v: f"{v:8.3f}" if v is not None else f"{'-':>8s}"
        print(f"{b:12s} {f(s0)} {f(r0_)} {f(g0)}   {f(s1)} {f(r1_)} {f(g1)}"
              + (f"   n={buckets['sim_v1'][b]['n']}/{buckets['real_v1'][b]['n']}"))

    cv2.imwrite(os.path.join(a.out, "grid_sim_v1.png"), grid(sets["sim_v1"]))
    cv2.imwrite(os.path.join(a.out, "grid_real_v1.png"), grid(sets["real_v1"]))
    print(f"\nfigures:")
    print(f"  {a.out}/grid_sim_v1.png, grid_real_v1.png")
    reproj_compare(a.real_v1, a.mask_dir, a.cam_v0, a.cam_v1,
                   os.path.join(a.out, "reproj_v0_vs_v1.jpg"))

    meta = json.load(open(os.path.splitext(a.real_v1)[0] + "_meta.json"))
    avail = meta["n"] + meta.get("empty_after_crop", 0)
    checks = {
        "A_real_available": {"value": int(avail), "limit": a.min_available,
                             "pass": bool(avail >= a.min_available)},
        "B_worst_ratio_gap": {"value": float(worst), "bucket": worst_b,
                              "limit": a.max_ratio_gap,
                              "pass": bool(worst <= a.max_ratio_gap)},
    }
    print(f"\nchecks:")
    print(f"  A real frames available : {avail} (>= {a.min_available})  "
          f"{'PASS' if checks['A_real_available']['pass'] else 'FAIL'}")
    print(f"  B worst ratio gap       : {worst:.3f} in bucket {worst_b} "
          f"(<= {a.max_ratio_gap})  "
          f"{'PASS' if checks['B_worst_ratio_gap']['pass'] else 'FAIL'}")
    print(f"  C visual                : inspect {a.out}/reproj_v0_vs_v1.jpg")

    with open(os.path.join(a.out, "data_stats.json"), "w") as f:
        json.dump({"stats": stats, "buckets": buckets, "checks": checks}, f, indent=2)


if __name__ == "__main__":
    main()
