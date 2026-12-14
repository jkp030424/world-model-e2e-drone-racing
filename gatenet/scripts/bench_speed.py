#!/usr/bin/env python
"""Single-frame latency for GateNet, with the measurement boundary made explicit.

The number quoted so far (25.6 ms median on MPS) came from eval_real.py's
time_inference(), which times ONLY model(x) with x already resident on the
device. That is the right number for "how fast is the network" and the wrong
number for "how fast can the drone close the loop", because it hides the
letterbox resize, the uint8->float normalise, the host->device copy, and the
sigmoid/threshold/upscale on the way back out.

So this measures two boundaries over the same frames:

  forward    model(x) only, x already on the device, sync'd after.
  end-to-end a BGR uint8 frame in RAM (what a camera hands you) -> binary mask
             at the original 1640x1232. Includes preprocess, H2D copy, forward,
             sigmoid, >0.5, D2H copy, NEAREST upscale.

JPEG decode is deliberately NOT in either: a drone gets frames from a sensor,
not from disk. It is reported separately so the gap is visible.

Timing notes that matter on MPS:
  * torch.mps.synchronize() after every timed region. Without it the queue
    returns immediately and you measure submission, not execution.
  * median + p95, not mean: the first frames after a lull hit a cold GPU clock
    and the mean chases those outliers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gnet.coco_data import load_coco                        # noqa: E402
from gnet.real_dataset import geometric, warp_image         # noqa: E402
from models.gatenet import build_model                      # noqa: E402

EXPORT = os.path.join(ROOT, "data", "roboflow_export_v1")
PNG_ROOT = os.path.join(ROOT, "data", "frames")


def sysinfo(device: str) -> dict:
    def sc(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:
            return ""
    gpu = ""
    for ln in sc("system_profiler", "SPDisplaysDataType").splitlines():
        if "Total Number of Cores" in ln:
            gpu = ln.split(":")[-1].strip()
            break
    return {
        "hw_model": sc("sysctl", "-n", "hw.model"),
        "chip": sc("sysctl", "-n", "machdep.cpu.brand_string"),
        "gpu_cores": gpu,
        "cpu_cores": sc("sysctl", "-n", "hw.ncpu"),
        "cpu_perf_cores": sc("sysctl", "-n", "hw.perflevel0.physicalcpu"),
        "cpu_eff_cores": sc("sysctl", "-n", "hw.perflevel1.physicalcpu"),
        "memory_gb": round(int(sc("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "macos": sc("sw_vers", "-productVersion"),
        "macos_build": sc("sw_vers", "-buildVersion"),
        "python": sys.version.split()[0],
        "arch": platform.machine(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "device": device,
        "torch_threads": torch.get_num_threads(),
    }


def preprocess(img: np.ndarray, size, device, dtype) -> torch.Tensor:
    """Exactly what GateCocoDataset does at eval (aug=None), plus the H2D copy."""
    h, w = img.shape[:2]
    _, crop, rwh, ang, flip = geometric((w, h), size, None, random.Random(0))
    out = warp_image(img, crop, rwh, ang, flip, size)
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
    return x.to(device, dtype=dtype)


def postprocess(logits: torch.Tensor, dst_wh) -> np.ndarray:
    p = (torch.sigmoid(logits[0, 0]).float() > 0.5).to(torch.uint8).cpu().numpy()
    return cv2.resize(p, dst_wh, interpolation=cv2.INTER_NEAREST)


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    med = float(np.median(a))
    return {"n": int(a.size), "median_ms": round(med, 2),
            "mean_ms": round(float(a.mean()), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "min_ms": round(float(a.min()), 2),
            "max_ms": round(float(a.max()), 2),
            "fps_median": round(1000.0 / med, 1)}


@torch.no_grad()
def run(model, imgs, device, size, dtype, warmup: int, n: int) -> dict:
    sync = torch.mps.synchronize if device.type == "mps" else (lambda: None)
    pick = lambda i: imgs[i % len(imgs)]                      # noqa: E731

    # ---- forward only: tensors staged on the device up front ---- #
    # Take [-1] inside the timed region exactly as the end-to-end loop does.
    # Keeping the whole 5-head tuple alive instead pushes the deep-supervision
    # heads' deallocation into the NEXT iteration's timed window and inflates
    # this number by ~3.5 ms on MPS, which is how the two boundaries ended up
    # disagreeing about the same forward pass.
    # Stage only the distinct frames and cycle them, rather than one tensor per
    # iteration: holding warmup+n inputs resident at once is a memory-pressure
    # confound that has nothing to do with how fast the network runs.
    staged = [preprocess(im, size, device, dtype) for im in imgs]
    for i in range(warmup):
        model(staged[i % len(staged)], return_logits=True)[-1]
    sync()
    t_fwd = []
    for i in range(n):
        x = staged[i % len(staged)]
        t0 = time.perf_counter()
        model(x, return_logits=True)[-1]
        sync()
        t_fwd.append((time.perf_counter() - t0) * 1000.0)
    del staged

    # ---- end to end, plus a per-stage breakdown from the same loop ---- #
    for i in range(warmup):
        postprocess(model(preprocess(pick(i), size, device, dtype),
                          return_logits=True)[-1], (1640, 1232))
    sync()
    t_e2e, t_pre, t_net, t_post = [], [], [], []
    for i in range(n):
        img = pick(i)
        wh = (img.shape[1], img.shape[0])
        t0 = time.perf_counter()
        x = preprocess(img, size, device, dtype)
        sync()
        t1 = time.perf_counter()
        logits = model(x, return_logits=True)[-1]
        sync()
        t2 = time.perf_counter()
        postprocess(logits, wh)
        t3 = time.perf_counter()
        t_pre.append((t1 - t0) * 1000.0)
        t_net.append((t2 - t1) * 1000.0)
        t_post.append((t3 - t2) * 1000.0)
        t_e2e.append((t3 - t0) * 1000.0)

    return {"forward_only": stats(t_fwd), "end_to_end": stats(t_e2e),
            "stage_preprocess": stats(t_pre), "stage_forward": stats(t_net),
            "stage_postprocess": stats(t_post)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "real_v1",
                                                   "best.pt"))
    ap.add_argument("--devices", default="mps,cpu")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--frames", type=int, default=20, help="distinct frames cycled")
    ap.add_argument("--fp16", action="store_true", help="also time half on MPS")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "eval_real_v1",
                                                  "speed.json"))
    args = ap.parse_args()
    size = (args.width, args.height)

    ck = torch.load(args.ckpt, map_location="cpu")
    frames = load_coco(os.path.join(EXPORT, "valid", "_annotations.coco.json"))
    paths = []
    for fr in frames:
        p = os.path.join(PNG_ROOT, fr.clip, fr.orig)
        if os.path.exists(p):
            paths.append(p)
    paths = paths[:args.frames]

    t0 = time.perf_counter()
    imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in paths]
    decode_ms = (time.perf_counter() - t0) / len(imgs) * 1000.0
    hw = {f"{i.shape[1]}x{i.shape[0]}" for i in imgs}

    base = sysinfo("")
    print(json.dumps(base, indent=2, ensure_ascii=False))
    print(f"\ncheckpoint {args.ckpt}: epoch {ck.get('epoch')}, "
          f"width_factor {ck.get('width_factor', 4.0)}")
    print(f"frames {len(imgs)} at {sorted(hw)}, "
          f"PNG decode {decode_ms:.1f} ms/frame (excluded from the timings)")
    print(f"input {args.width}x{args.height}, batch 1, "
          f"warmup {args.warmup}, timed {args.n}\n")

    results = {"env": base, "checkpoint": {
        "path": os.path.relpath(args.ckpt, ROOT), "epoch": ck.get("epoch"),
        "val_iou_lab": ck.get("val_iou_lab")},
        "conditions": {"batch_size": 1, "input_wh": list(size),
                       "source_wh": sorted(hw), "warmup": args.warmup,
                       "timed_iters": args.n, "distinct_frames": len(imgs),
                       "png_decode_ms_per_frame": round(decode_ms, 2)},
        "runs": {}}

    for name in args.devices.split(","):
        name = name.strip()
        if not name:
            continue
        device = torch.device(name)
        model = build_model(width_factor=ck.get("width_factor", 4.0)).to(device)
        model.load_state_dict(ck["model"])
        model.train(False)
        results["checkpoint"]["params"] = model.num_parameters()

        combos = [("fp32", torch.float32)]
        if args.fp16 and name == "mps":
            combos.append(("fp16", torch.float16))
        for prec, dtype in combos:
            m = model.half() if dtype is torch.float16 else model.float()
            key = f"{name}_{prec}"
            r = run(m, imgs, device, size, dtype, args.warmup, args.n)
            results["runs"][key] = r
            print(f"[{key}]")
            for k in ("forward_only", "end_to_end", "stage_preprocess",
                      "stage_forward", "stage_postprocess"):
                s = r[k]
                print(f"  {k:18s} median {s['median_ms']:7.2f} ms  "
                      f"p95 {s['p95_ms']:7.2f}  ({s['fps_median']:6.1f} fps)")
            print()
        model.float()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
