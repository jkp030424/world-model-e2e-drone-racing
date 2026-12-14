"""Build the eval set's blob table once and cache it.

Every sweep run is scored on the same held-out sim frames, and the expensive
half of that scoring -- tracing each blob back to the gate that produced it and
working out which gate the drone flies at next -- depends only on the sim data,
not on the generator. v1 recomputed it per generator; here it is computed once
and reused, which also guarantees all four v2 evaluations are scored against a
bit-identical table.

The work itself is v1's: scripts/analyze_small_blobs.build_blob_table is
imported rather than copied, so the category definitions (A far / B clipped /
C side-on), the per-gate re-render assignment and the gate-plane crossing test
are literally the same code that produced ANALYSIS_SMALL_BLOBS.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scripts.analyze_small_blobs as asb            # noqa: E402
import camera_cfg                                    # noqa: E402  (set up by asb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/v2/sim_t30_eval/sim_masks.npz")
    ap.add_argument("--states", default=os.path.join(
        ROOT, "handoff/data/flight_states_7k2.78M_team44up.npz"))
    ap.add_argument("--side-deg", type=float, default=60.0)
    ap.add_argument("--out", default="out/v2/sim_t30_eval/blob_table.json")
    a = ap.parse_args()

    z = np.load(a.sim)
    masks, idx, c_e, rs = z["masks"], z["state_index"], z["c_e"], z["rs_s"]
    states = np.load(a.states)
    print(f"{len(masks)} held-out sim frames from {a.sim}")

    ns = SimpleNamespace(side_deg=a.side_deg)
    rows, _, next_gate = asb.build_blob_table(ns, masks, idx, c_e, rs, states)

    n_cat = {c: sum(1 for r in rows if r["cat"] == c) for c in asb.CATS}
    n_next = sum(1 for r in rows if r["is_next"])
    print("categories: " + "  ".join(f"{k} {v}" for k, v in n_cat.items()))
    print(f"blobs belonging to the next gate: {n_next}")
    for bi, bn in enumerate(asb.SIZE_NAMES):
        n = sum(1 for r in rows if r["bucket"] == bi)
        nn = sum(1 for r in rows if r["bucket"] == bi and r["is_next"])
        print(f"  {bn:7s} {n:5d} blobs  ({nn} on the next gate)")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"sim": a.sim, "side_deg": a.side_deg,
                   "size": camera_cfg.IMAGE_SIZE,
                   "blank_rows": camera_cfg.BLANK_ROWS,
                   "n_frames": int(len(masks)), "by_category": n_cat,
                   "next_gate": [int(g) for g in next_gate],
                   "rows": rows}, f)
    print(f"wrote {a.out}: {len(rows)} blobs")


if __name__ == "__main__":
    main()
