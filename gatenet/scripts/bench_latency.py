#!/usr/bin/env python
"""Measure forward-pass latency per input resolution.

REFERENCE ONLY. The deployment target is a Jetson running TensorRT; a Mac MPS
number says nothing about that. It is here to compare resolutions and width
factors against each other, not to predict onboard frame rate.

Usage:
  python scripts/bench_latency.py --device mps --sizes 360x240 480x320 720x480
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gatenet import build_model


def parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="optional; random weights otherwise")
    ap.add_argument("--width-factor", type=float, default=4.0)
    ap.add_argument("--sizes", nargs="+", default=["360x240", "480x320", "720x480"])
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--full-res-only", action="store_true",
                    help="time only the head deployment uses")
    ap.add_argument("--out", default=None, help="write results as JSON")
    args = ap.parse_args()

    wf = args.width_factor
    state = None
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu")
        wf = ckpt.get("width_factor", wf)
        state = ckpt["model"]
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available())
                          else "cpu")
    model = build_model(width_factor=wf)
    if state is not None:
        model.load_state_dict(state)
    model.to(device).eval()

    print(f"device={device}  width_factor={wf}  params={model.num_parameters():,}  "
          f"batch={args.batch_size}")
    print(f"{'size':<12}{'mean ms':>10}{'median':>10}{'p90':>10}{'FPS':>9}")

    results = []
    with torch.no_grad():
        for s in args.sizes:
            w, h = parse_size(s)
            x = torch.rand(args.batch_size, 3, h, w, device=device)
            for _ in range(args.warmup):
                model.predict(x) if args.full_res_only else model(x)
            sync(device)
            ts = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                model.predict(x) if args.full_res_only else model(x)
                sync(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
            a = np.asarray(ts)
            row = {"size": f"{w}x{h}", "mean_ms": float(a.mean()),
                   "median_ms": float(np.median(a)), "p90_ms": float(np.percentile(a, 90)),
                   "fps": float(args.batch_size * 1000.0 / a.mean())}
            results.append(row)
            print(f"{row['size']:<12}{row['mean_ms']:>10.2f}{row['median_ms']:>10.2f}"
                  f"{row['p90_ms']:>10.2f}{row['fps']:>9.1f}")

    payload = {"device": str(device), "width_factor": wf,
               "parameters": model.num_parameters(), "batch_size": args.batch_size,
               "iters": args.iters, "full_res_only": args.full_res_only,
               "results": results,
               "note": "reference only; deployment target is Jetson/TensorRT"}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
