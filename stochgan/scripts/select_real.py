"""Real side, pass 2: pick ~3000 spaced frames and re-project them to 64x64.

Separate from pass 1 on purpose. The full-resolution masks are already on disk,
so when a camera calibration arrives only this script needs re-running --
point --camera at the new yaml and the 64x64 set is rebuilt without touching
GateNet.

Per clip the survivors are thinned by even spacing over frame index, which
maximises the time between kept frames (at 80 Hz neighbours are near-identical).
A clip that cannot fill its share hands the remainder to the others.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import reproject                 # noqa: E402


def allocate(avail: dict[str, int], total: int) -> dict[str, int]:
    """Equal share per clip; shortfalls spill over to clips that have room."""
    clips = sorted(avail)
    quota = {c: 0 for c in clips}
    left = total
    pool = set(clips)
    while left > 0 and pool:
        share = max(1, left // len(pool))
        for c in sorted(pool):
            if left <= 0:
                break
            take = min(share, avail[c] - quota[c], left)
            quota[c] += take
            left -= take
        pool = {c for c in pool if avail[c] > quota[c]}
    return quota


def thin_min_gap(v: list[int], gap: int) -> list[int]:
    """Greedy left-to-right: keep a frame only if it is >= gap past the last kept.

    Greedy is optimal for this (classic interval scheduling), so the result is
    the largest subset of the clip that honours the spacing -- i.e. the ceiling
    the per-clip quota has to work under.
    """
    out: list[int] = []
    for i in v:
        if not out or i - out[-1] >= gap:
            out.append(i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="out/real/pool.csv")
    ap.add_argument("--masks", default="out/real/masks_full")
    ap.add_argument("--camera", default="configs/camera_v0.yaml")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-gap", type=int, default=10,
                    help="minimum video frames between kept frames (0 = off)")
    ap.add_argument("--out", default="out/real/real_masks.npz")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pool)))
    rp = reproject.from_yaml(a.camera)

    # Re-project the whole pool first: the nominal K crops the sides, so some
    # frames lose their only gate here. Selecting afterwards keeps the per-clip
    # quota exact and the spacing honest.
    cache: dict[tuple[str, int], np.ndarray] = {}
    by_clip: dict[str, list[int]] = {}
    dropped = 0
    for r in rows:
        c, i = r["clip"], int(r["frame_index"])
        full = cv2.imread(os.path.join(a.masks, f"{c}_{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        m = rp(full > 127)
        if not m.any():
            dropped += 1
            continue
        cache[(c, i)] = m
        by_clip.setdefault(c, []).append(i)
    for c in by_clip:
        by_clip[c].sort()
    print(f"{dropped} of {len(rows)} pool frames became empty after the 64x64 crop\n")

    # Spacing before quota: enforcing --min-gap caps what each clip can offer,
    # and the quota is then shared out over those caps. Spacing wins over equal
    # per-clip shares, so a short clip simply contributes fewer frames.
    avail = {c: len(v) for c, v in by_clip.items()}
    spaced = {c: thin_min_gap(by_clip[c], a.min_gap) for c in by_clip}
    cap = {c: len(v) for c, v in spaced.items()}
    quota = allocate(cap, a.n)
    picks = {}
    for c in sorted(by_clip):
        v, k = spaced[c], quota[c]
        # linspace only ever removes frames, so the min-gap guarantee survives
        p = [v[i] for i in np.linspace(0, len(v) - 1, k).round().astype(int)] if k else []
        picks[c] = sorted(set(p))
    total = sum(len(p) for p in picks.values())

    print(f"min gap {a.min_gap} frames (={a.min_gap / 79.8:.3f}s), target {a.n}")
    print("clip     pool   spaced  selected   share  spacing(frames)")
    sel: list[tuple[str, int]] = []
    for c in sorted(picks):
        pick = picks[c]
        gaps = np.diff(pick) if len(pick) > 1 else np.array([0])
        print(f"{c:7s} {avail[c]:6d} {cap[c]:8d} {len(pick):9d} "
              f"{len(pick) / total * 100:6.1f}%  median {int(np.median(gaps))}"
              f" (={np.median(gaps) / 79.8:.2f}s), min {int(gaps.min())}")
        sel += [(c, i) for i in pick]

    masks = np.stack([cache[s] for s in sel])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, masks=masks,
                        clip=np.array([c for c, _ in sel]),
                        frame_index=np.array([i for _, i in sel]))
    meta = {"n": int(len(masks)), "camera_config": a.camera,
            "min_gap_frames": a.min_gap, "fps": 79.8, "target_n": a.n,
            "per_clip": {c: int(sum(1 for cc, _ in sel if cc == c))
                         for c in sorted(by_clip)},
            "reprojection": rp.meta, "empty_after_crop": dropped}
    with open(os.path.splitext(a.out)[0] + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {a.out}: {len(masks)} masks {masks.shape[1:]} uint8 "
          f"{{{masks.min()}, {masks.max()}}}")


if __name__ == "__main__":
    main()
