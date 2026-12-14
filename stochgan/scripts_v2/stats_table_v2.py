"""t30 sim against the real flight-path set, with t40 and t50 alongside.

The question this answers is the one check B asked in v1 and got a bad answer
to: at each apparent gate size, do the two domains agree about what a gate
looks like? thickness/extent is the scale-invariant form of that -- a gate
twice as far has half the thickness AND half the extent, so the ratio
separates "the band really is thicker" from "the gates are just closer".

t40 (what v1 trained on) and t50 are printed in the same table so the cost or
benefit of moving the mount to the confirmed 30 deg is visible rather than
assumed. Those two sets are read from out/sim_v1_* and never written.

Writes out/v2/stats_table.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))

import metrics_v2 as M                                      # noqa: E402


def summarize(masks: np.ndarray, size: int, blank: int) -> dict:
    rows = M.blob_rows(masks, size, blank)
    out = {"n_frames": int(len(masks)), "n_blobs": int(len(rows)),
           "buckets": M.thickness_by_bucket(rows)}
    out.update(M.frame_shape_stats(masks))
    out["frac_blobs_lt_12px"] = float((rows[:, 0] < 12).mean()) if len(rows) else None
    out["hole_rate_overall"] = float(rows[:, 4].mean()) if len(rows) else None
    out["edge_rate_overall"] = float(rows[:, 3].mean()) if len(rows) else None
    out["thickness_overall"] = float(rows[:, 1].mean()) if len(rows) else None
    out["thickness_ratio_overall"] = (
        float((rows[:, 1] / rows[:, 0]).mean()) if len(rows) else None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="out/v2/real/real_masks.npz")
    ap.add_argument("--t30", default="out/v2/sim_t30/sim_masks.npz")
    ap.add_argument("--t40", default="out/sim_v1_t40/sim_masks.npz")
    ap.add_argument("--t50", default="out/sim_v1_t50/sim_masks.npz")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--blank", type=int, default=8)
    ap.add_argument("--out", default="out/v2/stats_table.json")
    a = ap.parse_args()

    sets = {}
    for name, path in (("real (fast path)", a.real), ("sim t30", a.t30),
                       ("sim t40", a.t40), ("sim t50", a.t50)):
        if not os.path.exists(path):
            print(f"skipping {name}: {path} not found")
            continue
        sets[name] = summarize(np.load(path)["masks"], a.size, a.blank)
        print(f"{name:18s} {sets[name]['n_frames']:5d} frames, "
              f"{sets[name]['n_blobs']:6d} blobs >= 4px")

    order = [k for k in ("real (fast path)", "sim t30", "sim t40", "sim t50")
             if k in sets]
    ref = "real (fast path)"

    def table(title, pick, fmt="{:9.3f}", gap=True):
        print(f"\n{title}")
        head = f"  {'size':8s}" + "".join(f"{k:>18s}" for k in order)
        print(head)
        for bn in M.SIZE_NAMES:
            cells = []
            for k in order:
                d = sets[k]["buckets"][bn]
                if not d["n"]:
                    cells.append(f"{'-':>18s}")
                    continue
                v = pick(d)
                s = fmt.format(v)
                if gap and k != ref and sets[ref]["buckets"][bn]["n"]:
                    s += f" ({v - pick(sets[ref]['buckets'][bn]):+.3f})"
                cells.append(f"{s:>18s}")
            print(f"  {bn:8s}" + "".join(cells))
        print(f"  {'n/bucket':8s}" + "".join(
            f"{'/'.join(str(sets[k]['buckets'][b]['n']) for b in M.SIZE_NAMES):>18s}"
            for k in order))

    table("thickness / extent by blob size   (gap vs real in brackets)",
          lambda d: d["thickness_ratio"])
    table("thickness (px) by blob size", lambda d: d["thickness"],
          fmt="{:9.2f}")
    table("hole retention rate by blob size", lambda d: d["hole_rate"],
          fmt="{:9.1%}", gap=False)
    table("touching the live-area edge, by blob size",
          lambda d: d["edge_rate"], fmt="{:9.1%}", gap=False)

    print(f"\nwhole-set numbers")
    print(f"  {'metric':24s}" + "".join(f"{k:>18s}" for k in order))
    for key, f in (("pixel_ratio", "{:18.4f}"),
                   ("blobs_per_frame", "{:18.3f}"),
                   ("one_blob_frac", "{:18.1%}"),
                   ("thickness_overall", "{:18.3f}"),
                   ("thickness_ratio_overall", "{:18.4f}"),
                   ("frac_blobs_lt_12px", "{:18.1%}"),
                   ("hole_rate_overall", "{:18.1%}"),
                   ("edge_rate_overall", "{:18.1%}")):
        print(f"  {key:24s}" + "".join(f.format(sets[k][key]) for k in order))

    # the check-B style verdict: worst thickness/extent gap on a bucket where
    # both sides have enough blobs to mean anything
    print(f"\nworst thickness/extent gap against real "
          f"(buckets with >= 50 blobs on both sides)")
    verdict = {}
    for k in order:
        if k == ref:
            continue
        worst, wb = 0.0, None
        for bn in M.SIZE_NAMES:
            d, r = sets[k]["buckets"][bn], sets[ref]["buckets"][bn]
            if min(d["n"], r["n"]) < 50:
                continue
            g = abs(d["thickness_ratio"] - r["thickness_ratio"])
            if g > worst:
                worst, wb = g, bn
        verdict[k] = {"worst_gap": worst, "bucket": wb}
        print(f"  {k:18s} {worst:.3f} in bucket {wb}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"sets": sets, "worst_gap_vs_real": verdict,
                   "paths": {"real": a.real, "t30": a.t30,
                             "t40": a.t40, "t50": a.t50}}, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
