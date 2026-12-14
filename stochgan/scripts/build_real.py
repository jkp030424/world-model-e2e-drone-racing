"""Real side, pass 1: video frames -> GateNet masks -> contamination filter.

Decodes gatenet/data/raw/*.mp4 (1640x1232 @ ~80 Hz), runs the frozen GateNet
checkpoint over every Nth frame, and keeps only frames that survive four cuts:

  excluded_v6   the frame (or a neighbour) is on gatenet's red-wall exclusion
                list, built by hand+geometry over the labelled set
  train_leak    the frame (or a neighbour within +-2) was in GateNet's TRAIN
                split -- the network has memorised those, so its mask there is
                cleaner than it would be in the field. valid frames are fine
  red_wall      the same solid_red_block / wall_fused_gate geometry rules, now
                measured on the predicted mask (stochgan.blobfilter)
  empty         no gate pixels at all; the sim side has none of these either

bg is skipped entirely: it is gate-free background footage.
Surviving masks are written at FULL resolution so that re-projecting to 64x64
with a new camera calibration never needs the network to run again.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch

GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"
sys.path.insert(0, GATENET)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnet.coco_data import letterbox            # noqa: E402
from models.gatenet import build_model          # noqa: E402
from stochgan import blobfilter                 # noqa: E402

NET_WH = (384, 288)
CLIPS = ["blur", "g14", "g23", "track"]         # bg has no gates


def parse_name(fn: str) -> tuple[str, int]:
    """'addv_g14_007312.png' / 'bg_000039.png' -> (clip, frame_index)."""
    stem = fn[:-4] if fn.endswith(".png") else fn
    parts = stem.split("_")
    return parts[-2], int(parts[-1])


def load_exclusions(radius_v6: int, radius_train: int):
    """(clip, frame_index) -> reason, expanded by a neighbourhood radius."""
    bad: dict[tuple[str, int], str] = {}

    def mark(clip, idx, reason, radius):
        for d in range(-radius, radius + 1):
            bad.setdefault((clip, idx + d), reason)

    with open(os.path.join(GATENET, "data", "excluded_v6.csv")) as f:
        for row in csv.DictReader(f):
            clip, idx = parse_name(row["filename"])
            mark(clip, idx, "excluded_v6", radius_v6)

    with open(os.path.join(GATENET, "data", "labels_v6.json")) as f:
        labels = json.load(f)
    n_train = 0
    for rec in labels["frames"]:
        if rec["split"] == "train":
            mark(rec["clip"], int(rec["frame_index"]), "train_leak", radius_train)
            n_train += 1
    print(f"exclusions: {len(bad)} (clip, frame) keys from excluded_v6 "
          f"(+-{radius_v6}) and {n_train} train frames (+-{radius_train})")
    return bad


def load_net(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = build_model(width_factor=ck.get("width_factor", 4.0)).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"GateNet {ckpt_path}: epoch {ck.get('epoch')}, "
          f"val_iou_lab {ck.get('val_iou_lab'):.4f}, wf {ck.get('width_factor')}")
    return net


def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    lb = letterbox(frame_bgr, NET_WH, pad_value=0)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(GATENET, "runs/real_v1/best.pt"))
    ap.add_argument("--videos", default=os.path.join(GATENET, "data/raw"))
    ap.add_argument("--every", type=int, default=5, help="candidate every N video frames")
    ap.add_argument("--radius-v6", type=int, default=3)
    ap.add_argument("--radius-train", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="out/real")
    a = ap.parse_args()

    mask_dir = os.path.join(a.out, "masks_full")
    os.makedirs(mask_dir, exist_ok=True)
    bad = load_exclusions(a.radius_v6, a.radius_train)
    net = load_net(a.ckpt, a.device)

    rows, counts = [], {}
    for clip in CLIPS:
        c = {k: 0 for k in ("candidates", "excluded_v6", "train_leak",
                            "empty", "red_wall", "kept")}
        cap = cv2.VideoCapture(os.path.join(a.videos, f"{clip}.mp4"))
        idx, batch, batch_idx = 0, [], []

        def flush():
            if not batch:
                return
            x = torch.from_numpy(np.stack(batch)).to(a.device)
            with torch.no_grad():
                prob = net.predict(x)[:, 0].float().cpu().numpy()
            for fi, pr in zip(batch_idx, prob):
                small = (pr > a.threshold).astype(np.uint8)
                full = cv2.resize(small, (1640, 1232), interpolation=cv2.INTER_NEAREST)
                if not full.any():
                    c["empty"] += 1
                    continue
                reason, detail, bl = blobfilter.verdict(full)
                if reason:
                    c["red_wall"] += 1
                    continue
                cv2.imwrite(os.path.join(mask_dir, f"{clip}_{fi:06d}.png"), full * 255)
                rows.append({"clip": clip, "frame_index": fi,
                             "area": int(full.sum()), "n_blobs": len(bl),
                             "max_fill": round(max((b["fill_ratio"] for b in bl),
                                                   default=0.0), 4)})
                c["kept"] += 1
            batch.clear()
            batch_idx.clear()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % a.every == 0:
                c["candidates"] += 1
                why = bad.get((clip, idx))
                if why:
                    c[why] += 1
                else:
                    batch.append(preprocess(frame))
                    batch_idx.append(idx)
                    if len(batch) >= a.batch:
                        flush()
            idx += 1
        flush()
        cap.release()
        counts[clip] = c
        print(f"{clip:6s} " + "  ".join(f"{k}={v}" for k, v in c.items()))

    with open(os.path.join(a.out, "pool.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "frame_index", "area",
                                          "n_blobs", "max_fill"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "pool_counts.json"), "w") as f:
        json.dump({"counts": counts, "every": a.every,
                   "radius_v6": a.radius_v6, "radius_train": a.radius_train,
                   "ckpt": a.ckpt, "threshold": a.threshold}, f, indent=2)
    print(f"\npool: {len(rows)} frames -> {a.out}/pool.csv, masks in {mask_dir}")


if __name__ == "__main__":
    main()
