"""Step 2: sample frames at even time spacing, with near-duplicate substitution.

    python tools/labeling/sample_frames.py

Rules baked in here (from the spec):
  * even spacing computed from the clip's own length, per-clip target counts
  * if a candidate is nearly identical to the previously KEPT frame, walk
    forward a few frames and take a different one instead (recorded as
    `dedup_shift` in the index so the substitution is auditable)
  * blur is NEVER a rejection reason -- the blur clip exists precisely to teach
    the network motion blur
  * split is by TIME, not random: the last 20% of each clip is valid. A random
    split would leak, because frames 1/80 s apart are essentially the same
    picture and would land on both sides.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C


def plan_targets(n_frames: int, target: int) -> list[int]:
    """Evenly spaced frame indices, centred inside their own bucket.

    Bucket centres rather than linspace endpoints: endpoints put a sample on the
    very first and very last frame, which are the two most likely to be a
    partially-exposed or truncated frame.
    """
    if target >= n_frames:
        return list(range(n_frames))
    step = n_frames / target
    return [min(n_frames - 1, int(round((i + 0.5) * step))) for i in range(target)]


def sample_clip(clip: str, spec: dict, max_shift: int, hamming_min: int,
                png_level: int) -> list[dict]:
    path = os.path.join(C.RAW_DIR, f"{clip}.mp4")
    info = C.probe(path)
    n, fps = info["frames"], info["fps"]
    targets = plan_targets(n, spec["target"])
    valid_from_s = info["seconds"] * (1.0 - C.VALID_TAIL_FRACTION)

    out_dir = os.path.join(C.FRAME_DIR, clip)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(path)
    rows: list[dict] = []
    prev_hash = None
    ti = 0
    idx = 0
    substitutions = 0

    while ti < len(targets):
        ok = cap.grab()
        if not ok:
            break
        lo = targets[ti]
        if idx < lo:
            idx += 1
            continue
        if idx > lo + max_shift:
            # exhausted the search window: fall back to the planned frame by
            # re-seeking, rather than silently dropping the sample.
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            ok, frame = cap.read()
            if ok:
                rows.append(_emit(clip, lo, frame, fps, valid_from_s, out_dir,
                                  0, png_level))
                prev_hash = C.phash(frame)
            ti += 1
            idx = lo + 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            continue

        ok, frame = cap.retrieve()
        if not ok or frame is None:
            idx += 1
            continue

        h = C.phash(frame)
        shift = idx - lo
        if prev_hash is not None and C.hamming(h, prev_hash) < hamming_min:
            idx += 1          # too similar to what we already kept -> step on
            continue

        rows.append(_emit(clip, idx, frame, fps, valid_from_s, out_dir,
                          shift, png_level))
        if shift:
            substitutions += 1
        prev_hash = h
        ti += 1
        idx += 1

    cap.release()
    n_valid = sum(1 for r in rows if r["split"] == "valid")
    print(f"{clip:6s} planned {spec['target']:4d} -> kept {len(rows):4d} "
          f"(train {len(rows) - n_valid}, valid {n_valid}), "
          f"{substitutions} duplicate substitutions")
    return rows


def _emit(clip: str, frame_index: int, frame: np.ndarray, fps: float,
          valid_from_s: float, out_dir: str, shift: int, png_level: int) -> dict:
    t = frame_index / fps if fps else 0.0
    fn = f"{clip}_{frame_index:06d}.png"
    cv2.imwrite(os.path.join(out_dir, fn), frame,
                [cv2.IMWRITE_PNG_COMPRESSION, png_level])
    h, w = frame.shape[:2]
    return {
        "filename": fn,
        "clip": clip,
        "frame_index": frame_index,
        "time_s": round(t, 4),
        "split": "valid" if t >= valid_from_s else "train",
        "width": w,
        "height": h,
        "dedup_shift": shift,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=list(C.CLIP_SPEC))
    ap.add_argument("--max-shift", type=int, default=40,
                    help="frames to walk forward looking for a different frame")
    ap.add_argument("--hamming-min", type=int, default=6,
                    help="min phash Hamming distance (of 63 bits) to accept")
    ap.add_argument("--png-level", type=int, default=3,
                    help="PNG compression effort; lossless at every level")
    args = ap.parse_args()

    rows: list[dict] = []
    for clip in args.clips:
        rows += sample_clip(clip, C.CLIP_SPEC[clip], args.max_shift,
                            args.hamming_min, args.png_level)
    rows.sort(key=lambda r: (r["clip"], r["frame_index"]))
    C.write_index(rows)
    print(f"\n{len(rows)} frames -> {C.INDEX_CSV}")


if __name__ == "__main__":
    main()
