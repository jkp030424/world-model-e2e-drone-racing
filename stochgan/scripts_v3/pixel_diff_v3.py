#!/usr/bin/env python
"""Pixel-level difference of the two 64x64 mask transforms:
  sim render  -> StochGAN G (v3, draw 0)      out/v3/train_set/sim_masks.npz vs out/v3/eval/gen_draw0.npz
  GT label    -> GateNet (v2 flight path)     out/v3/baseline/valid64.npz (gt, pred)

    python scripts_v3/pixel_diff_v3.py --out out/v3/pixel_diff

Per pair (input A -> output B, both {0,1}):
  added    = B & ~A   (pixels the transform turned on)
  removed  = A & ~B   (pixels it turned off)
  flip rate = (added+removed) / max(1, |A|)
  where: distance of every flipped pixel to A's gate/background boundary
         (d=1: touching the boundary, i.e. edge jitter; d>=3: new specks or lost bars)
Writes pixel_diff.json and grid.png (rows: sim | G | diff  ||  GT | GateNet | diff;
diff colours: white = kept, red = added, blue = removed).
"""
import argparse
import json
import os

import cv2
import numpy as np


def dist_to_boundary(a):
    """Chebyshev distance of every pixel to the nearest pixel of the other class."""
    a = a.astype(np.uint8)
    din = cv2.distanceTransform(a, cv2.DIST_C, 3)          # inside: dist to background
    dout = cv2.distanceTransform(1 - a, cv2.DIST_C, 3)     # outside: dist to gate
    return np.where(a > 0, din, dout)


def summarise(A, B):
    A, B = A.astype(bool), B.astype(bool)
    add = (B & ~A).reshape(len(A), -1).sum(1)
    rem = (A & ~B).reshape(len(A), -1).sum(1)
    na = A.reshape(len(A), -1).sum(1)
    nonempty = na > 0
    inter = (A & B).reshape(len(A), -1).sum(1)
    union = (A | B).reshape(len(A), -1).sum(1)
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    dh = {"1": 0, "2": 0, "3-5": 0, "6+": 0}
    for a, b in zip(A, B):
        f = a ^ b
        if not f.any():
            continue
        d = dist_to_boundary(a)[f] if a.any() else np.full(int(f.sum()), 99.0)
        dh["1"] += int((d <= 1).sum())
        dh["2"] += int((d == 2).sum())
        dh["3-5"] += int(((d >= 3) & (d <= 5)).sum())
        dh["6+"] += int((d >= 6).sum())
    tot = max(1, sum(dh.values()))
    return {"n": int(len(A)),
            "gate_px_in_mean": float(na.mean()),
            "gate_px_out_mean": float(B.reshape(len(B), -1).sum(1).mean()),
            "added_px_mean": float(add.mean()), "removed_px_mean": float(rem.mean()),
            "flip_rate_nonempty": float(((add + rem)[nonempty] / na[nonempty]).mean()),
            "iou_mean": float(iou.mean()),
            "unchanged_frames": float(((add + rem) == 0).mean()),
            "flipped_px_by_dist_to_boundary": {k: round(v / tot, 4) for k, v in dh.items()}}


def diff_rgb(a, b, s=4):
    a, b = a.astype(bool), b.astype(bool)
    im = np.zeros((64, 64, 3), np.uint8)
    im[a & b] = (255, 255, 255)
    im[b & ~a] = (40, 40, 255)      # added: red (BGR)
    im[a & ~b] = (255, 120, 30)     # removed: blue
    return cv2.resize(im, (64 * s, 64 * s), interpolation=cv2.INTER_NEAREST)


def gray(m, s=4):
    return cv2.cvtColor(cv2.resize((m > 0).astype(np.uint8) * 255, (64 * s, 64 * s),
                                   interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def pick(A, k, rng):
    na = A.reshape(len(A), -1).sum(1)
    idx = np.where(na > 0)[0]
    idx = idx[np.argsort(na[idx])]
    return idx[np.linspace(0, len(idx) - 1, k).round().astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/v3/train_set/sim_masks.npz")
    ap.add_argument("--gen", default="out/v3/eval/gen_draw0.npz")
    ap.add_argument("--baseline", default="out/v3/baseline/valid64.npz")
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--out", default="out/v3/pixel_diff")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = (np.load(a.sim)["masks"] > 0).astype(np.uint8)
    G = (np.load(a.gen)["masks"] > 0).astype(np.uint8)
    z = np.load(a.baseline)
    T, P = (z["gt"] > 0).astype(np.uint8), (z["pred"] > 0).astype(np.uint8)
    res = {"sim->G": summarise(S, G), "GT->GateNet": summarise(T, P)}
    json.dump(res, open(os.path.join(a.out, "pixel_diff.json"), "w"), indent=1)

    rng = np.random.default_rng(0)
    i_s, i_t = pick(S, a.rows, rng), pick(T, a.rows, rng)
    sep = np.full((256, 12, 3), 90, np.uint8)
    rows = [np.hstack([gray(S[i]), gray(G[i]), diff_rgb(S[i], G[i]), sep,
                       gray(T[j]), gray(P[j]), diff_rgb(T[j], P[j])])
            for i, j in zip(i_s, i_t)]
    rows = [cv2.copyMakeBorder(r, 2, 2, 0, 0, cv2.BORDER_CONSTANT, value=(90, 90, 90)) for r in rows]
    head = np.full((30, rows[0].shape[1], 3), 30, np.uint8)
    for x, t in zip([0, 256, 512, 780, 1036, 1292],
                    ["sim", "StochGAN G(sim)", "diff", "GT", "GateNet", "diff"]):
        cv2.putText(head, t, (x + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "grid.png"), np.vstack([head] + rows))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
