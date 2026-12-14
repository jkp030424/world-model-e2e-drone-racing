"""Check B across tilt presets: thickness/extent, hole rate and fill by size.

The v1 check failed at 8-23 px because sim gates there were solid while the
real ones still had an opening, which inflates 2*max(distanceTransform). Tilt
is the obvious suspect -- a camera angled further up sees gates more obliquely,
and an oblique opening closes. This table is how we tell whether lowering the
tilt actually moves it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import maskstats                   # noqa: E402

EDGES = [4, 8, 12, 16, 24, 32, 48, 65]


def profile(masks: np.ndarray) -> dict:
    """Per blob: extent, thickness, has_hole, fill_ratio -> bucketed means."""
    rec = []
    for m in masks:
        b = (m > 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            comp = (lab == i).astype(np.uint8)
            cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            holes = any(hier[0][j][3] != -1 and cv2.contourArea(cnts[j]) >= 1
                        for j in range(len(cnts)))
            hull = cv2.contourArea(cv2.convexHull(cnts[0]))
            dt = cv2.distanceTransform(
                cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                cv2.DIST_L2, 5)
            rec.append((max(w, h), 2.0 * float(dt.max()), float(holes),
                        area / hull if hull > 0 else 1.0))
    r = np.array(rec, float)
    out = {}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        key = f"{lo}-{hi - 1}"
        out[key] = {"n": int(len(s)),
                    "ratio": float((s[:, 1] / s[:, 0]).mean()) if len(s) else None,
                    "hole": float(s[:, 2].mean()) if len(s) else None,
                    "fill": float(s[:, 3].mean()) if len(s) else None}
    out["_extent_p50"] = float(np.median(r[:, 0]))
    out["_n_blobs"] = int(len(r))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="out/real_v1/real_masks.npz")
    ap.add_argument("--sim", nargs="+",
                    default=["t50=out/sim_v1_t50/sim_masks.npz",
                             "t40=out/sim_v1_t40/sim_masks.npz"],
                    help="name=path pairs")
    ap.add_argument("--max-ratio-gap", type=float, default=0.05)
    ap.add_argument("--min-n", type=int, default=50,
                    help="buckets thinner than this on either side cannot fail")
    ap.add_argument("--out", default="out/report_v1/tilt_compare.json")
    a = ap.parse_args()

    real = profile(np.load(a.real)["masks"])
    sims = {}
    for spec in a.sim:
        name, path = spec.split("=", 1)
        sims[name] = profile(np.load(path)["masks"])

    names = list(sims)
    print(f"real: {real['_n_blobs']} blobs, extent p50 {real['_extent_p50']:.0f} px")
    for n in names:
        print(f"{n:>4s}: {sims[n]['_n_blobs']} blobs, "
              f"extent p50 {sims[n]['_extent_p50']:.0f} px")

    print(f"\nthickness / extent")
    print(f"{'extent':10s} {'real':>7s} " +
          " ".join(f"{n:>7s} {'gap':>6s}" for n in names))
    worst = {n: (0.0, None) for n in names}
    for b in [k for k in real if not k.startswith("_")]:
        line = f"{b:10s} {real[b]['ratio']:7.3f} " if real[b]["ratio"] is not None \
            else f"{b:10s} {'-':>7s} "
        for n in names:
            s = sims[n][b]
            if s["ratio"] is None or real[b]["ratio"] is None:
                line += f"{'-':>7s} {'-':>6s} "
                continue
            gap = abs(s["ratio"] - real[b]["ratio"])
            line += f"{s['ratio']:7.3f} {gap:6.3f} "
            if min(s["n"], real[b]["n"]) >= a.min_n and gap > worst[n][0]:
                worst[n] = (gap, b)
        print(line + f"  n={real[b]['n']}/" + "/".join(str(sims[n][b]['n']) for n in names))

    for label, key in (("hole rate", "hole"), ("fill ratio", "fill")):
        print(f"\n{label}")
        print(f"{'extent':10s} {'real':>7s} " + " ".join(f"{n:>7s}" for n in names))
        for b in [k for k in real if not k.startswith("_")]:
            f = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
            print(f"{b:10s} {f(real[b][key])} " +
                  " ".join(f(sims[n][b][key]) for n in names))

    print(f"\ncheck B (gap <= {a.max_ratio_gap}, buckets with >= {a.min_n} blobs both sides)")
    res = {}
    for n in names:
        g, b = worst[n]
        ok = g <= a.max_ratio_gap
        res[n] = {"worst_gap": g, "bucket": b, "pass": bool(ok)}
        print(f"  {n}: worst {g:.3f} in {b}  {'PASS' if ok else 'FAIL'}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"real": real, "sims": sims, "check_b": res}, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
