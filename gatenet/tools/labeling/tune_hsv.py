"""Step 3: tune the red-mask S/V lower bounds and eyeball the result.

    python tools/labeling/tune_hsv.py --sweep        # numbers only
    python tools/labeling/tune_hsv.py --overlays     # write montages to inspect
    python tools/labeling/tune_hsv.py --save         # freeze into hsv_config.json

20 frames per clip, evenly spaced over the samples we already took. The hue
bands are fixed by the spec (0-10 and 170-179); only S/V are tuned, because
that is what actually separates "painted gate" from "brownish floor" -- both
sit in the red hue band, they differ in saturation.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C

TUNE_DIR = os.path.join(C.REVIEW_DIR, "hsv_tuning")
N_PER_CLIP = 20


def tune_frames(clip: str, rows: list[dict], n: int = N_PER_CLIP) -> list[dict]:
    sel = [r for r in rows if r["clip"] == clip]
    if len(sel) <= n:
        return sel
    step = len(sel) / n
    return [sel[min(len(sel) - 1, int(round((i + 0.5) * step)))] for i in range(n)]


def sweep(rows: list[dict], s_vals: list[int], v_vals: list[int]) -> None:
    cache: dict[str, list[tuple[str, np.ndarray]]] = {}
    for clip in C.CLIP_SPEC:
        cache[clip] = [(r["filename"], cv2.imread(C.frame_path(clip, r["filename"])))
                       for r in tune_frames(clip, rows)]

    print("area% = mean fraction of the image inside the red mask (after morphology)")
    print("blobs = mean number of surviving level-0 contours (>= min_area_px)")
    hdr = f"{'s_min':>5s} {'v_min':>5s} | " + " | ".join(
        f"{c:>5s} area%  blobs" for c in C.CLIP_SPEC)
    print(hdr)
    for s in s_vals:
        for v in v_vals:
            cfg = C.RedConfig(s_min=s, v_min=v)
            line = f"{s:5d} {v:5d} |"
            for clip in C.CLIP_SPEC:
                areas, blobs = [], []
                for _, img in cache[clip]:
                    m = C.red_mask(img, cfg)
                    areas.append(m.mean())
                    sh = C.extract_shapes(m, cfg)
                    blobs.append(len([x for x in sh if x.cls == "gate_outer"]))
                line += f" {'':5s} {100 * np.mean(areas):5.2f} {np.mean(blobs):6.2f} |"
            print(line)


def overlays(rows: list[dict], cfg: C.RedConfig, tag: str, scale: float = 0.35
             ) -> None:
    out_dir = os.path.join(TUNE_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)
    for clip in C.CLIP_SPEC:
        tiles = []
        for r in tune_frames(clip, rows):
            img = cv2.imread(C.frame_path(clip, r["filename"]))
            m = C.red_mask(img, cfg)
            vis = img.copy()
            vis[m > 0] = (0.35 * vis[m > 0] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
            cnts = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2]
            cv2.drawContours(vis, cnts, -1, (0, 0, 255), 3)
            vis = cv2.resize(vis, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA)
            cv2.putText(vis, f"{r['filename']}  {100 * m.mean():.2f}%",
                        (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            tiles.append(vis)
        cols = 4
        h, w = tiles[0].shape[:2]
        while len(tiles) % cols:
            tiles.append(np.zeros((h, w, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + cols])
                          for i in range(0, len(tiles), cols)])
        p = os.path.join(out_dir, f"{clip}.jpg")
        cv2.imwrite(p, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("wrote", p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--overlays", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--s-min", type=int, default=None)
    ap.add_argument("--v-min", type=int, default=None)
    ap.add_argument("--tag", default="candidate")
    args = ap.parse_args()

    rows = C.read_index()
    if args.sweep:
        sweep(rows, [80, 110, 130, 150, 180], [40, 60, 80])
    cfg = C.RedConfig()
    if args.s_min is not None:
        cfg.s_min = args.s_min
    if args.v_min is not None:
        cfg.v_min = args.v_min
    if args.overlays:
        overlays(rows, cfg, args.tag)
    if args.save:
        cfg.to_json(C.HSV_JSON)
        print("saved", C.HSV_JSON, cfg)


if __name__ == "__main__":
    main()
