"""Real side, v2: the same GateNet masks, but down the FLIGHT path to 64x64.

v1 took the research route: GateNet on a letterboxed 384x288 frame, the mask
upsampled NEAREST to 1640x1232, then undistorted and re-projected onto the
nominal camera at 8x supersampling and area-averaged down to 64x64
(stochgan/reproject.py). Nothing in flight does that -- it is far too slow.

What the airframe actually runs is gatenet/handoff_boseong:

  1640x1232 --INTER_AREA--> 384x288 --GateNet--> 288x384 logits
    --sigmoid>=0.5--> {0,255} --ONE cv2.remap--> 64x64

Two things differ, and both change the mask the policy sees:

  input scale   training letterboxed 1640 into 383 px and padded a column; the
                flight path scales straight to 384, a 0.16% horizontal stretch
  sampling      the research path area-averages 8x8 supersamples per output
                pixel; the flight remap takes ONE bilinear sample. A 2-3 px
                band is at the mercy of where that sample lands, so thin
                structure drops out instead of being averaged in

Since the generator is trained to match this real distribution and then runs
in front of the policy that eats THIS mask, v2 trains on the flight path.

The frame pool is v1's (out/real/pool.csv): the contamination cuts -- red-wall
exclusions, GateNet train-split leaks, blobfilter geometry -- are judgements
about which SCENE is usable and have nothing to do with resampling, so they
carry over unchanged. Only the geometry path is different.

Writes out/v2/real/:
  pool_fast64.npz   every pool frame down the fast path (so nothing re-decodes)
  real_masks.npz    the 3000 picked for training, same spacing rule as v1
  compare.json      paired fast-path vs research-path stats on identical frames
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"
HANDOFF_B = os.path.join(GATENET, "legacy", "handoff_boseong_v1_384x288")  # moved 2026-11-18 (v2 bundle replaced it)
sys.path.insert(0, GATENET)

from stochgan import maskstats                              # noqa: E402
from scripts.select_real import allocate, thin_min_gap      # noqa: E402

NET_W, NET_H = 384, 288


# --------------------------------------------------------------------- path

class FastPath:
    """gatenet_rt.pipeline stages 2-6, with the net on one device."""

    def __init__(self, ckpt: str, remap: str, device: str, threshold: float = 0.5):
        from models.gatenet import build_model
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net = build_model(width_factor=ck.get("width_factor", 4.0))
        self.net.load_state_dict(ck["model"])
        self.net.eval().to(device)
        self.device = device
        self.threshold = threshold
        z = np.load(remap, allow_pickle=False)
        self.map_x, self.map_y = z["map_x"], z["map_y"]
        self.remap_meta = json.loads(str(z["meta_json"]))
        print(f"GateNet {ckpt}: epoch {ck.get('epoch')}, "
              f"val_iou_lab {ck.get('val_iou_lab'):.4f}, wf {ck.get('width_factor')}")
        print(f"remap {remap}: {self.remap_meta['net_wh']} -> "
              f"{self.remap_meta['size']}, blank {self.remap_meta['blank_rows']}")

    def scale(self, frame_bgr: np.ndarray) -> np.ndarray:
        """1640x1232 -> 384x288. INTER_AREA, as gatenet_rt.pipeline.scale_cpu."""
        if frame_bgr.shape[:2] == (NET_H, NET_W):
            return frame_bgr
        return cv2.resize(frame_bgr, (NET_W, NET_H), interpolation=cv2.INTER_AREA)

    def preprocess(self, small_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    @torch.no_grad()
    def net_batch(self, batch: list[np.ndarray]) -> np.ndarray:
        """[(3,288,384)] -> (n,288,384) uint8 {0,255} after sigmoid + threshold."""
        x = torch.from_numpy(np.stack(batch)).to(self.device)
        # net.predict applies the sigmoid; pipeline.postprocess does the same
        # thing to the logits. Same arithmetic, one fewer copy.
        prob = self.net.predict(x)[:, 0].float().cpu().numpy()
        return ((prob >= self.threshold).astype(np.uint8)) * 255

    def to64(self, mask255: np.ndarray) -> np.ndarray:
        """(288,384) {0,255} -> (64,64) {0,1}. One remap, letterbox baked in."""
        r = cv2.remap(mask255, self.map_x, self.map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return (r >= self.threshold * 255).astype(np.uint8)


# --------------------------------------------------------------------- main

def run_pool(a, fp: FastPath) -> tuple[dict, list[str]]:
    """Sequential decode of each clip; fast path on the pool frames only.

    Sequential, not CAP_PROP_POS_FRAMES seeking: seeking on these H.264 files
    lands on the nearest keyframe and silently returns the wrong frame, and
    build_real.py (which produced the pool) decoded sequentially too, so this
    reads exactly the same images.
    """
    want: dict[str, set[int]] = {}
    for r in csv.DictReader(open(a.pool)):
        want.setdefault(r["clip"], set()).add(int(r["frame_index"]))
    clips = sorted(want)
    print(f"\npool: {sum(len(v) for v in want.values())} frames over "
          f"{len(clips)} clips ({', '.join(clips)})")

    out: dict[tuple[str, int], np.ndarray] = {}
    for clip in clips:
        path = os.path.join(a.videos, f"{clip}.mp4")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        need = want[clip]
        t0, idx, done = time.time(), 0, 0
        batch, batch_idx = [], []

        def flush():
            nonlocal done
            if not batch:
                return
            for fi, m255 in zip(batch_idx, fp.net_batch(batch)):
                out[(clip, fi)] = fp.to64(m255)
            done += len(batch)
            batch.clear()
            batch_idx.clear()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in need:
                batch.append(fp.preprocess(fp.scale(frame)))
                batch_idx.append(idx)
                if len(batch) >= a.batch:
                    flush()
            idx += 1
        flush()
        cap.release()
        print(f"  {clip:6s} {done:5d}/{len(need):5d} pool frames  "
              f"({idx} decoded, {time.time() - t0:.0f}s)")
        if done != len(need):
            print(f"  WARNING {clip}: {len(need) - done} pool frames not found "
                  f"in the video (only {idx} frames decoded)")
    return out, clips


def select(masks: dict, a) -> list[tuple[str, int]]:
    """v1's rule, unchanged: drop empties, min-gap thin, equal per-clip quota."""
    by_clip: dict[str, list[int]] = {}
    dropped = 0
    for (c, i), m in sorted(masks.items()):
        if not m.any():
            dropped += 1
            continue
        by_clip.setdefault(c, []).append(i)
    for c in by_clip:
        by_clip[c].sort()
    print(f"\n{dropped} of {len(masks)} pool frames are empty after the "
          f"64x64 remap")

    spaced = {c: thin_min_gap(v, a.min_gap) for c, v in by_clip.items()}
    cap = {c: len(v) for c, v in spaced.items()}
    quota = allocate(cap, a.n)
    print(f"min gap {a.min_gap} frames (={a.min_gap / 79.8:.3f}s), target {a.n}")
    print("clip     pool   spaced  selected   share  spacing(frames)")
    sel: list[tuple[str, int]] = []
    for c in sorted(by_clip):
        v, k = spaced[c], quota[c]
        p = sorted(set(v[i] for i in
                       np.linspace(0, len(v) - 1, k).round().astype(int))) if k else []
        gaps = np.diff(p) if len(p) > 1 else np.array([0])
        print(f"{c:7s} {len(by_clip[c]):6d} {cap[c]:8d} {len(p):9d} "
              f"{len(p) / max(1, a.n) * 100:6.1f}%  median {int(np.median(gaps))}"
              f" (={np.median(gaps) / 79.8:.2f}s), min {int(gaps.min())}")
        sel += [(c, i) for i in p]
    return sel, dropped


def paired_compare(masks: dict, research_npz: str) -> dict:
    """Fast vs research path on the SAME frames -- the only honest comparison.

    v1's selection and v2's cannot be assumed equal (different frames go empty
    after the crop), so comparing the two 3000-frame sets would confound the
    path change with the frames chosen. This restricts both sides to v1's
    selected frames that the fast path also produced.
    """
    z = np.load(research_npz)
    keys = list(zip([str(c) for c in z["clip"]], [int(i) for i in z["frame_index"]]))
    have = [k for k in keys if k in masks]
    i_res = [i for i, k in enumerate(keys) if k in masks]
    print(f"\npaired comparison on {len(have)} of {len(keys)} frames v1 selected")

    res = z["masks"][i_res]
    fast = np.stack([masks[k] for k in have])
    out = {"n": len(have), "research": maskstats.summarize(res),
           "fast": maskstats.summarize(fast)}

    a, b = res.reshape(len(res), -1) > 0, fast.reshape(len(fast), -1) > 0
    inter, union = (a & b).sum(1), (a | b).sum(1)
    out["iou_research_vs_fast"] = float(
        np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean())
    out["empty_in_fast"] = int((~b.any(1)).sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="out/real/pool.csv")
    ap.add_argument("--videos", default=os.path.join(GATENET, "data/raw"))
    ap.add_argument("--ckpt", default=os.path.join(GATENET, "runs/real_v1/best.pt"))
    ap.add_argument("--remap", default=os.path.join(
        HANDOFF_B, "configs/remap_384x288_to_64.npz"))
    ap.add_argument("--research", default="out/real_v1/real_masks.npz")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-gap", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="out/v2/real")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    fp = FastPath(a.ckpt, a.remap, a.device, a.threshold)
    masks, clips = run_pool(a, fp)

    keys = sorted(masks)
    np.savez_compressed(
        os.path.join(a.out, "pool_fast64.npz"),
        masks=np.stack([masks[k] for k in keys]),
        clip=np.array([k[0] for k in keys]),
        frame_index=np.array([k[1] for k in keys]))
    print(f"wrote {a.out}/pool_fast64.npz: {len(keys)} frames")

    sel, dropped = select(masks, a)
    sel_masks = np.stack([masks[k] for k in sel])
    np.savez_compressed(os.path.join(a.out, "real_masks.npz"), masks=sel_masks,
                        clip=np.array([c for c, _ in sel]),
                        frame_index=np.array([i for _, i in sel]))
    meta = {"n": int(len(sel_masks)), "path": "flight fast path",
            "pipeline": "1640x1232 -INTER_AREA-> 384x288 -> GateNet -> "
                        "sigmoid>=0.5 -> one cv2.remap -> 64x64",
            "remap": a.remap, "remap_meta": fp.remap_meta,
            "gatenet_ckpt": a.ckpt, "threshold": a.threshold,
            "pool": a.pool, "pool_n": len(masks),
            "min_gap_frames": a.min_gap, "fps": 79.8, "target_n": a.n,
            "empty_after_remap": dropped,
            "per_clip": {c: int(sum(1 for cc, _ in sel if cc == c))
                         for c in clips}}
    with open(os.path.join(a.out, "real_masks_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {a.out}/real_masks.npz: {len(sel_masks)} masks "
          f"{sel_masks.shape[1:]} uint8")

    cmp = paired_compare(masks, a.research) if os.path.exists(a.research) else {}
    if cmp:
        print(f"\n{'metric':22s} {'research (v1)':>16s} {'fast (v2)':>12s} "
              f"{'change':>10s}")
        for k in ("pixel_ratio", "thickness", "thickness_ratio"):
            r, f_ = cmp["research"][k]["mean"], cmp["fast"][k]["mean"]
            print(f"{k:22s} {r:16.4f} {f_:12.4f} {(f_ / r - 1) * 100:9.1f}%")
        for k in ("n_blobs",):
            r, f_ = cmp["research"][k]["mean"], cmp["fast"][k]["mean"]
            print(f"{k + '/frame':22s} {r:16.3f} {f_:12.3f} "
                  f"{(f_ / r - 1) * 100:9.1f}%")
        for nm in ("research", "fast"):
            h = cmp[nm]["n_blobs"]["hist"]
            tot = sum(h.values())
            print(f"  {nm:8s} 1-blob frames {h.get(1, 0) / tot:.1%}, "
                  f"blobs/frame hist " + " ".join(
                      f"{k}:{v * 100 // tot}%" for k, v in sorted(h.items())[:6]))
        print(f"IoU research vs fast on the same frame: "
              f"{cmp['iou_research_vs_fast']:.4f}")
        print(f"frames empty in fast but kept by v1: {cmp['empty_in_fast']}")
        with open(os.path.join(a.out, "compare.json"), "w") as f:
            json.dump(cmp, f, indent=2)


if __name__ == "__main__":
    main()
