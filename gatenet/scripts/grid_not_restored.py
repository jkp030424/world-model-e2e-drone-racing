#!/usr/bin/env python
"""One-sheet grid of the removed blobs that were NOT restored (verdict=not_gate).

    python scripts/grid_not_restored.py [--out data/review_removed_not_gate_grid.png]

Each tile: crop of the original 1640x1232 frame around the blob bbox (40% margin,
min 360 px side), blob bbox drawn in yellow, caption "#idx clip/frame" + note.
"""
import argparse
import csv
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TILE, CAP, COLS = 300, 46, 9


def frame_path(orig):
    stem = os.path.splitext(orig)[0]
    for p in ("addv_", "add_"):
        if stem.startswith(p):
            stem = stem[len(p):]
            break
    return os.path.join(DATA, "frames", stem.rsplit("_", 1)[0], orig)


def tile(r):
    img = cv2.imread(frame_path(r["filename"]))
    H, W = img.shape[:2]
    x, y, w, h = (int(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    side = max(360, int(max(w, h) * 1.4))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(np.clip(cx - side / 2, 0, max(0, W - side)))
    y0 = int(np.clip(cy - side / 2, 0, max(0, H - side)))
    x1, y1 = min(W, x0 + side), min(H, y0 + side)
    t = img.copy()
    th = max(3, side // 90)
    cv2.rectangle(t, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), th)
    t = t[y0:y1, x0:x1]
    s = TILE / max(t.shape[:2])
    t = cv2.resize(t, (round(t.shape[1] * s), round(t.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((TILE + CAP, TILE, 3), 30, np.uint8)
    out[:t.shape[0], :t.shape[1]] = t
    name = os.path.splitext(r["filename"])[0].replace("add_", "").replace("addv_", "")
    cv2.putText(out, f"#{r['idx']} {name}", (4, TILE + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, (r["note"] or "")[:44], (4, TILE + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (180, 220, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=os.path.join(DATA, "review_removed_verdict_v1.csv"))
    ap.add_argument("--out", default=os.path.join(DATA, "review_removed_not_gate_grid.png"))
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.verdict)) if r["verdict"] == "not_gate"]
    tiles = [tile(r) for r in rows]
    while len(tiles) % COLS:
        tiles.append(np.full_like(tiles[0], 30))
    pad = lambda t: cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(80, 80, 80))
    grid = np.vstack([np.hstack([pad(t) for t in tiles[i:i + COLS]])
                      for i in range(0, len(tiles), COLS)])
    cv2.imwrite(a.out, grid)
    print(f"{len(rows)} blobs -> {a.out} {grid.shape[1]}x{grid.shape[0]}")


if __name__ == "__main__":
    main()
