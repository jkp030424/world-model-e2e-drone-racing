"""Stage 1 report: grids, domain statistics, and GateNet overlays to eyeball."""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import maskstats               # noqa: E402

GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"


def grid(masks: np.ndarray, k: int = 64, cols: int = 8, scale: int = 3,
         seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(masks), min(k, len(masks)), replace=False)
    tiles = [np.pad(masks[i] * 255, 1, constant_values=90) for i in pick]
    rows = [np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)]
    g = np.concatenate(rows, 0)
    return cv2.resize(g, (g.shape[1] * scale, g.shape[0] * scale),
                      interpolation=cv2.INTER_NEAREST)


def overlays(pool_csv: str, mask_dir: str, out_dir: str, per_clip: int = 16) -> None:
    """GateNet mask drawn over the source frame, 16 per clip, 4x4 sheets."""
    import csv
    rows = list(csv.DictReader(open(pool_csv)))
    by_clip: dict[str, list[int]] = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(int(r["frame_index"]))
    os.makedirs(out_dir, exist_ok=True)
    for clip, idxs in sorted(by_clip.items()):
        idxs = sorted(idxs)
        pick = [idxs[i] for i in np.linspace(0, len(idxs) - 1, per_clip).round().astype(int)]
        cap = cv2.VideoCapture(os.path.join(GATENET, "data/raw", f"{clip}.mp4"))
        tiles = []
        for fi in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            m = cv2.imread(os.path.join(mask_dir, f"{clip}_{fi:06d}.png"),
                           cv2.IMREAD_GRAYSCALE) > 127
            vis = frame.copy()
            vis[m] = (0.35 * vis[m] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 0, 255), 3)
            vis = cv2.resize(vis, (410, 308))
            cv2.putText(vis, f"{clip}_{fi:06d}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 2)
            tiles.append(vis)
        cap.release()
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[r:r + 4], 1)
                                for r in range(0, len(tiles), 4)], 0)
        p = os.path.join(out_dir, f"overlay_{clip}.jpg")
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  {p} ({len(pick)} frames)")


def audit_grid(real_npz: str, mask_dir: str, out_path: str, k: int = 100,
               cols: int = 10, tile: int = 240, seed: int = 7) -> None:
    """k random frames OF THE FINAL SET, overlaid on their source video frame.

    This is the red-wall spot check: a 64x64 mask alone cannot tell you whether
    a white blob is a gate or a wall the network fused onto one, so the frames
    are drawn from real_masks.npz itself rather than from the wider pool.
    """
    z = np.load(real_npz)
    clip, fidx = z["clip"], z["frame_index"]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(clip), min(k, len(clip)), replace=False),
                  key=lambda i: (str(clip[i]), int(fidx[i])))

    caps: dict[str, cv2.VideoCapture] = {}
    tiles = []
    for i in pick:
        c, fi = str(clip[i]), int(fidx[i])
        if c not in caps:
            caps[c] = cv2.VideoCapture(os.path.join(GATENET, "data/raw", f"{c}.mp4"))
        caps[c].set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = caps[c].read()
        if not ok:
            continue
        m = cv2.imread(os.path.join(mask_dir, f"{c}_{fi:06d}.png"),
                       cv2.IMREAD_GRAYSCALE) > 127
        vis = frame.copy()
        vis[m] = (0.4 * vis[m] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
        vis = cv2.resize(vis, (tile, int(tile * 0.75)))
        cv2.putText(vis, f"{c}_{fi}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(vis, 1, 1, 1, 1, cv2.BORDER_CONSTANT,
                                        value=(60, 60, 60)))
    for cap in caps.values():
        cap.release()
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[r:r + cols], 1)
                            for r in range(0, len(tiles), cols)], 0)
    cv2.imwrite(out_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  {out_path} ({len(pick)} frames from the final set)")


def fmt(d: dict) -> str:
    return (f"{d['mean']:.4f} ± {d['std']:.4f}   "
            f"p5 {d['p5']:.3f} | p50 {d['p50']:.3f} | p95 {d['p95']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/sim/sim_masks.npz")
    ap.add_argument("--real", default="out/real/real_masks.npz")
    ap.add_argument("--pool", default="out/real/pool.csv")
    ap.add_argument("--mask-dir", default="out/real/masks_full")
    ap.add_argument("--out", default="out/report")
    ap.add_argument("--overlays", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sim = np.load(a.sim)["masks"]
    real = np.load(a.real)["masks"]
    cv2.imwrite(os.path.join(a.out, "grid_sim.png"), grid(sim))
    cv2.imwrite(os.path.join(a.out, "grid_real.png"), grid(real))
    print(f"grids -> {a.out}/grid_sim.png, grid_real.png")

    stats = {"sim": maskstats.summarize(sim), "real": maskstats.summarize(real)}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'metric':22s} {'sim':46s} real")
    for key in ("pixel_ratio", "thickness", "thickness_ratio",
                "thickness_ratio_interior"):
        print(f"{key:22s} {fmt(stats['sim'][key]):46s} {fmt(stats['real'][key])}")
    for d, name in ((stats["sim"], "sim"), (stats["real"], "real")):
        h = d["n_blobs"]["hist"]
        tot = sum(h.values())
        print(f"n_blobs {name:14s} " + "  ".join(
            f"{k}:{v * 100 // tot}%" for k, v in sorted(h.items())[:6]))

    if a.overlays:
        print("\noverlays:")
        audit_grid(a.real, a.mask_dir, os.path.join(a.out, "audit_real_100.jpg"))
        overlays(a.pool, a.mask_dir, os.path.join(a.out, "overlays"))


if __name__ == "__main__":
    main()
