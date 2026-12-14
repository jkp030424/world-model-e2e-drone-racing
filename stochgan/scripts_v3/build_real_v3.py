#!/usr/bin/env python
"""Real domain v3: hand-held videos -> the v2 FLIGHT path -> 64x64 {0,255}.

    python scripts_v3/build_real_v3.py --videos ../gatenet/data/raw --out out/v3/real

Mask path = gatenet/handoff_boseong_v2 file-input path, imported from that
bundle so it cannot drift:
    frame -> cv2 INTER_AREA 320x240 -> gatenet_K remap (linear)
          -> GateNet (appendix A, runs/u320 best) -> sigmoid >= 0.5
          -> INTER_AREA 64x64 -> >= 0.5 -> {0,255}

Frame choice = v1's rules (scripts/build_real.py + select_real.py), in SECONDS:
    candidate every --every-s           (v1: every 5 frames @ 80 Hz = 0.0625 s)
    excluded_v6 neighbours +- --radius-v6-s   (v1: 3 frames  = 0.0375 s)
    GateNet-train neighbours +- --radius-train-s (v1: 2 frames = 0.025 s)
    red wall: blobfilter.verdict on the predicted mask, scaled to 1640x1232
              (nearest) so v1's pixel thresholds apply unchanged
    spacing: >= --min-gap-s between kept frames  (v1: 10 frames = 0.125 s)
    clip balance: equal share per clip, shortfall spills over (v1 allocate)
Exclusions are keyed by video stem == gatenet clip name; videos with other
names (e.g. future Jetson recordings) simply get no label-based exclusions.

Change vs v1: empty predictions are KEPT as a separate pool (flag empty=1)
instead of dropped, because sim v4 has 31 % gate-less frames and step 5 has to
be able to match that. bg.mp4 contributes only to that pool.

Writes:
  pool64.npz      every surviving candidate: masks (N,64,64) uint8 {0,255},
                  clip, frame_index, t_s, empty
  real_masks.npz  >= --n non-empty frames, spaced + clip-balanced
  empty_masks.npz the empty pool after the same spacing rule
  meta.json       counts per clip and every parameter
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
GATENET = os.path.abspath(os.path.join(ROOT, "..", "gatenet"))
BUNDLE = os.path.join(GATENET, "handoff_boseong_v2")
sys.path.insert(0, BUNDLE)

from gatenet_rt import pipeline as P                  # noqa: E402  (bundle)
from models.gatenet import build_model               # noqa: E402  (bundle copy)
from stochgan import blobfilter                       # noqa: E402
from scripts.select_real import allocate              # noqa: E402


def parse_name(fn):
    stem = fn[:-4] if fn.endswith(".png") else fn
    p = stem.split("_")
    return p[-2], int(p[-1])


def load_exclusions(gdata, fps_of, r6_s, rt_s):
    bad = {}

    def mark(clip, idx, why, r_s):
        fps = fps_of.get(clip)
        if fps is None:
            return
        r = int(round(r_s * fps))
        for d in range(-r, r + 1):
            bad.setdefault((clip, idx + d), why)

    if gdata:
        for row in csv.DictReader(open(os.path.join(gdata, "excluded_v6.csv"))):
            c, i = parse_name(row["filename"])
            mark(c, i, "excluded_v6", r6_s)
        for rec in json.load(open(os.path.join(gdata, "labels_v6.json")))["frames"]:
            if rec["split"] == "train":
                mark(rec["clip"], int(rec["frame_index"]), "train_leak", rt_s)
    return bad


def thin_min_gap_t(ts, gap):
    out = []
    for i, t in ts:
        if not out or t - out[-1][1] >= gap - 1e-9:
            out.append((i, t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="folder of videos (any res, stem = clip)")
    ap.add_argument("--ckpt", default=os.path.join(BUNDLE, "runs/u320/best.pt"))
    ap.add_argument("--remap", default=os.path.join(BUNDLE, "configs/remap_320x240.npz"))
    ap.add_argument("--gatenet-data", default=os.path.join(GATENET, "data"),
                    help="for excluded_v6.csv / labels_v6.json; '' = no label exclusions")
    ap.add_argument("--every-s", type=float, default=5 / 80)
    ap.add_argument("--min-gap-s", type=float, default=10 / 80)
    ap.add_argument("--radius-v6-s", type=float, default=3 / 80)
    ap.add_argument("--radius-train-s", type=float, default=2 / 80)
    ap.add_argument("--gate-free", default="bg", help="comma list of clips with no gates")
    ap.add_argument("--n", type=int, default=3500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    vids = sorted(sum([glob.glob(os.path.join(a.videos, e))
                       for e in ("*.mp4", "*.mov", "*.avi", "*.mkv")], []))
    fps_of = {}
    for v in vids:
        c = cv2.VideoCapture(v)
        fps_of[os.path.splitext(os.path.basename(v))[0]] = c.get(cv2.CAP_PROP_FPS)
        c.release()
    bad = load_exclusions(a.gatenet_data, fps_of, a.radius_v6_s, a.radius_train_s)
    gate_free = set(x for x in a.gate_free.split(",") if x)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = build_model(width_factor=ck.get("width_factor", 4.0)).eval().to(a.device)
    net.load_state_dict(ck["model"])
    und = P.Undistort(a.remap)

    masks, meta_rows, counts = [], [], {}
    for v in vids:
        clip = os.path.splitext(os.path.basename(v))[0]
        fps = fps_of[clip]
        c = {k: 0 for k in ("candidates", "excluded_v6", "train_leak", "red_wall",
                            "empty", "kept_nonempty")}
        cap = cv2.VideoCapture(v)
        idx, next_t, bx, bi = 0, 0.0, [], []
        t0 = time.time()

        def flush():
            if not bx:
                return
            x = torch.from_numpy(np.concatenate(bx)).to(a.device)
            with torch.no_grad():
                z = net(x, return_logits=True)[-1][:, 0].float().cpu().numpy()
            for (fi, t), zz in zip(bi, z):
                m = P.postprocess(zz)                         # 240x320 {0,1}
                m64 = P.to64(m)
                empty = not m64.any()
                if m.any():
                    full = cv2.resize(m, (1640, 1232), interpolation=cv2.INTER_NEAREST)
                    why, _, _ = blobfilter.verdict(full)
                    if why:
                        c["red_wall"] += 1
                        continue
                # gate-free clips: a surviving detection is a false positive; it
                # stays in the pool (empty=0) but never enters real_masks.npz
                c["empty" if empty else "kept_nonempty"] += 1
                masks.append(m64)
                meta_rows.append((clip, fi, t, int(empty)))
            bx.clear()
            bi.clear()

        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = idx / fps
            if t + 1e-9 >= next_t:
                next_t += a.every_s
                c["candidates"] += 1
                why = bad.get((clip, idx))
                if why:
                    c[why] += 1
                else:
                    small = P.scale_cpu(fr)
                    bx.append(P.preprocess(und(small)))
                    bi.append((idx, t))
                    if len(bx) >= a.batch:
                        flush()
            idx += 1
        flush()
        cap.release()
        counts[clip] = c
        print(f"{clip:8s} fps {fps:.2f} " + " ".join(f"{k}={v}" for k, v in c.items())
              + f"  {time.time() - t0:.0f}s", flush=True)

    M = np.stack(masks).astype(np.uint8)
    clips = np.array([r[0] for r in meta_rows])
    fidx = np.array([r[1] for r in meta_rows])
    ts = np.array([r[2] for r in meta_rows])
    empty = np.array([r[3] for r in meta_rows], np.uint8)
    np.savez_compressed(os.path.join(a.out, "pool64.npz"), masks=M, clip=clips,
                        frame_index=fidx, t_s=ts, empty=empty)

    # spacing + clip balance on non-empty frames (bg/gate-free never in this set)
    by_clip = {}
    for i in np.where(empty == 0)[0]:
        if clips[i] in gate_free:
            continue
        by_clip.setdefault(clips[i], []).append((int(i), float(ts[i])))
    thinned = {k: thin_min_gap_t(sorted(v, key=lambda x: x[1]), a.min_gap_s)
               for k, v in by_clip.items()}
    quota = allocate({k: len(v) for k, v in thinned.items()}, a.n)
    sel = []
    for k, v in thinned.items():
        q = quota[k]
        if q >= len(v):
            sel += [i for i, _ in v]
        else:
            pick = np.round(np.linspace(0, len(v) - 1, q)).astype(int)
            sel += [v[j][0] for j in pick]
    sel = np.array(sorted(sel))
    np.savez_compressed(os.path.join(a.out, "real_masks.npz"), masks=M[sel] // 255,
                        clip=clips[sel], frame_index=fidx[sel], t_s=ts[sel], pool_index=sel)

    e_sel = []
    for k in sorted(set(clips)):
        v = sorted([(int(i), float(ts[i])) for i in np.where((empty == 1) & (clips == k))[0]],
                   key=lambda x: x[1])
        e_sel += [i for i, _ in thin_min_gap_t(v, a.min_gap_s)]
    e_sel = np.array(sorted(e_sel), int)
    np.savez_compressed(os.path.join(a.out, "empty_masks.npz"), masks=M[e_sel] // 255,
                        clip=clips[e_sel], frame_index=fidx[e_sel], t_s=ts[e_sel],
                        pool_index=e_sel)
    meta = {"args": vars(a), "fps": fps_of, "counts": counts,
            "pool": int(len(M)), "pool_nonempty": int((empty == 0).sum()),
            "thinned_nonempty_per_clip": {k: len(v) for k, v in thinned.items()},
            "quota": quota, "selected_nonempty": int(len(sel)),
            "selected_per_clip": {k: int((clips[sel] == k).sum()) for k in quota},
            "empty_after_spacing": int(len(e_sel)),
            "empty_per_clip": {k: int((clips[e_sel] == k).sum()) for k in sorted(set(clips))},
            "gatenet_ckpt_epoch": ck.get("epoch"), "gatenet_val_iou_lab": ck.get("val_iou_lab")}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("pool", "pool_nonempty", "selected_nonempty",
                                            "selected_per_clip", "empty_after_spacing",
                                            "empty_per_clip")}, indent=1))


if __name__ == "__main__":
    main()
