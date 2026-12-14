#!/usr/bin/env python
"""Step 5: compare sim vs real 64x64 mask distributions, then resample both so
they match, and write the GAN training set.

    python scripts_v3/dist_v3.py --sim data/sim_v4/stochgan_rendered_v1/rendered \
        --real out/v3/real --out out/v3/train_set

Per-domain statistics (blob = 8-connected component, edge = touches the
64x64 border; there are no blank rows any more):
  pixel_ratio          mean fraction of gate pixels per frame
  empty_frac           frames with no gate pixel
  centre_y histogram   blob centroid row, 8 bins of 8 rows (blob-weighted)
  size buckets         blob extent max(w,h): <4, 4-7, 8-11, 12-15, 16-23, 24+
  edge_frac            blobs touching the border (= clipped fragments)
  frame_edge_frac      non-empty frames whose LARGEST blob touches the border

Matching. Every frame gets a stratum (--strata full, the default):
  empty                                        or
  (number of blobs 1/2/3+, number of edge-touching blobs 0/1/2+,
   largest blob extent <16/16-23/24+, its centroid-row tercile)
--strata largest uses only the largest blob (edge, 6 size buckets, tercile);
it equalised the largest blob but left the blob-level gaps (v3 run 1).
Both domains then take exactly n(s) = min(avail_sim(s), avail_real(s)) frames
from every stratum (seeded random pick inside the stratum), optionally with the
empty stratum capped by --empty-frac. Identical stratum counts make the frame
level distributions equal by construction; the blob-level numbers above are
re-measured on the result to show how close they actually got.
Fails (exit 2) if either domain ends below --min-per-domain.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

SIZE_EDGES = [0, 4, 8, 12, 16, 24, 10 ** 9]
SIZE_NAMES = ["<4", "4-7", "8-11", "12-15", "16-23", "24+"]


def load_sim(path):
    if os.path.isdir(path):
        fs = sorted(glob.glob(os.path.join(path, "*.png")))
        m = np.stack([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in fs])
        return (m > 127).astype(np.uint8), [os.path.basename(f) for f in fs]
    z = np.load(path)
    return (z["masks"] > 0).astype(np.uint8), list(range(len(z["masks"])))


def load_real(d):
    a = np.load(os.path.join(d, "real_masks.npz"))
    e = np.load(os.path.join(d, "empty_masks.npz"))
    m = np.concatenate([a["masks"], e["masks"]]).astype(np.uint8)
    ids = ([f"{c}_{i:06d}" for c, i in zip(a["clip"], a["frame_index"])]
           + [f"{c}_{i:06d}" for c, i in zip(e["clip"], e["frame_index"])])
    return (m > 0).astype(np.uint8), ids


def bucket(ext):
    for i in range(len(SIZE_NAMES)):
        if SIZE_EDGES[i] <= ext < SIZE_EDGES[i + 1]:
            return i
    return len(SIZE_NAMES) - 1


def frame_blobs(m):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in st[k])
        out.append({"ext": max(w, h), "area": a, "cy": float(cen[k][1]),
                    "edge": bool(x == 0 or y == 0 or x + w == 64 or y + h == 64)})
    return out


def stats(masks):
    bl = [frame_blobs(m) for m in masks]
    allb = [b for f in bl for b in f]
    ne = [f for f in bl if f]
    cy = np.array([b["cy"] for b in allb])
    ext = np.array([b["ext"] for b in allb])
    sb = np.array([bucket(e) for e in ext])
    big = [max(f, key=lambda b: b["area"]) for f in ne]
    return {"n_frames": int(len(masks)),
            "pixel_ratio": float(masks.mean()),
            "empty_frac": float(np.mean([not f for f in bl])),
            "blobs_per_nonempty_frame": float(np.mean([len(f) for f in ne])) if ne else 0.0,
            "n_blobs": int(len(allb)),
            "edge_frac": float(np.mean([b["edge"] for b in allb])) if allb else None,
            "frame_edge_frac": float(np.mean([b["edge"] for b in big])) if big else None,
            "size_frac": {SIZE_NAMES[i]: float((sb == i).mean()) for i in range(len(SIZE_NAMES))},
            "size_edge_frac": {SIZE_NAMES[i]: (float(np.mean([b["edge"] for b, s in zip(allb, sb) if s == i]))
                                               if (sb == i).any() else None)
                               for i in range(len(SIZE_NAMES))},
            "centre_y_hist": np.histogram(cy, bins=8, range=(0, 64))[0].astype(float)
                             .__truediv__(max(1, len(cy))).round(4).tolist()}


def strata(masks, mode="largest"):
    """largest: (edge, size bucket, centre-row tercile) of the largest blob.
    full:    + number of blobs (1/2/3+) and number of edge blobs (0/1/2+), with
             the size coarsened to <16 / 16-23 / 24+ so strata stay populated."""
    out = []
    for m in masks:
        f = frame_blobs(m)
        if not f:
            out.append("empty")
            continue
        b = max(f, key=lambda b: b["area"])
        y = min(2, int(b["cy"] // (64 / 3)))
        if mode == "largest":
            out.append(f"e{int(b['edge'])}_s{bucket(b['ext'])}_y{y}")
        else:
            nb = min(3, len(f))
            ne = min(2, sum(x["edge"] for x in f))
            sz = 0 if b["ext"] < 16 else (1 if b["ext"] < 24 else 2)
            out.append(f"n{nb}_e{ne}_s{sz}_y{y}")
    return np.array(out)


def l1_hist(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--empty-frac", type=float, default=None,
                    help="cap the empty share of the matched set (default: whatever min() gives)")
    ap.add_argument("--min-per-domain", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strata", default="full", choices=["largest", "full"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    S, sid = load_sim(a.sim)
    R, rid = load_real(a.real)
    before = {"sim": stats(S), "real": stats(R)}

    ss, rs = strata(S, a.strata), strata(R, a.strata)
    keys = sorted(set(ss) | set(rs))
    n = {k: int(min((ss == k).sum(), (rs == k).sum())) for k in keys}
    if a.empty_frac is not None:
        ne = sum(v for k, v in n.items() if k != "empty")
        n["empty"] = min(n["empty"], int(round(a.empty_frac * ne / (1 - a.empty_frac))))
    pick_s, pick_r = [], []
    for k in keys:
        if n[k] == 0:
            continue
        pick_s += list(rng.choice(np.where(ss == k)[0], n[k], replace=False))
        pick_r += list(rng.choice(np.where(rs == k)[0], n[k], replace=False))
    pick_s, pick_r = np.sort(pick_s), np.sort(pick_r)
    after = {"sim": stats(S[pick_s]), "real": stats(R[pick_r])}

    def gap(d):
        return {"pixel_ratio": abs(d["sim"]["pixel_ratio"] - d["real"]["pixel_ratio"]),
                "empty_frac": abs(d["sim"]["empty_frac"] - d["real"]["empty_frac"]),
                "edge_frac": abs(d["sim"]["edge_frac"] - d["real"]["edge_frac"]),
                "size_L1": l1_hist(list(d["sim"]["size_frac"].values()),
                                   list(d["real"]["size_frac"].values())),
                "centre_y_L1": l1_hist(d["sim"]["centre_y_hist"], d["real"]["centre_y_hist"])}

    res = {"before": before, "after": after, "gap_before": gap(before), "gap_after": gap(after),
           "strata": {k: {"sim": int((ss == k).sum()), "real": int((rs == k).sum()), "taken": n[k]}
                      for k in keys},
           "n_per_domain": int(len(pick_s)), "args": vars(a)}
    json.dump(res, open(os.path.join(a.out, "dist.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "sim_masks.npz"), masks=S[pick_s],
                        ids=np.array(sid, dtype=object)[pick_s].astype(str))
    np.savez_compressed(os.path.join(a.out, "real_masks.npz"), masks=R[pick_r],
                        ids=np.array(rid)[pick_r])

    def row(name, f):
        print(f"{name:26s} " + "  ".join(f"{f(before[d]):>8}" for d in ("sim", "real"))
              + "  |  " + "  ".join(f"{f(after[d]):>8}" for d in ("sim", "real")))
    print(f"{'':26s} {'sim':>8}  {'real':>8}  |  {'sim':>8}  {'real':>8}   (before | after)")
    row("frames", lambda s: s["n_frames"])
    row("pixel_ratio", lambda s: f"{s['pixel_ratio']:.4f}")
    row("empty_frac", lambda s: f"{s['empty_frac']:.3f}")
    row("edge_frac (blobs)", lambda s: f"{s['edge_frac']:.3f}")
    row("largest blob on edge", lambda s: f"{s['frame_edge_frac']:.3f}")
    row("blobs/non-empty frame", lambda s: f"{s['blobs_per_nonempty_frame']:.2f}")
    for k in SIZE_NAMES:
        row(f"size {k}", lambda s, k=k: f"{s['size_frac'][k]:.3f}")
    for i in range(8):
        row(f"centre_y {8*i:2d}-{8*i+7:2d}", lambda s, i=i: f"{s['centre_y_hist'][i]:.3f}")
    print("gap before", json.dumps(res["gap_before"]))
    print("gap after ", json.dumps(res["gap_after"]))
    print(f"matched frames per domain: {len(pick_s)}")
    if len(pick_s) < a.min_per_domain:
        print(f"STOP: fewer than {a.min_per_domain} per domain")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
