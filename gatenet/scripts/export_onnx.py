#!/usr/bin/env python
"""Export a GateNet checkpoint to ONNX and report the max output discrepancy.

The ONNX graph is the handoff point to Jetson/TensorRT, so export always runs on
CPU with a FIXED input shape: TensorRT wants static shapes, and the MPS backend
is not bit-identical to CPU, which would pollute the discrepancy number.

Usage:
  python scripts/export_onnx.py --ckpt runs/synth10/best.pt --out runs/synth10/gatenet.onnx
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gatenet import build_model

OUTPUT_NAMES = ["mask_16", "mask_8", "mask_4", "mask_2", "mask_1"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None, help="default <ckpt dir>/gatenet.onnx")
    ap.add_argument("--width", type=int, default=None, help="default: checkpoint size")
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--full-res-only", action="store_true",
                    help="export only the 1/1 head (what deployment actually consumes)")
    ap.add_argument("--trials", type=int, default=8, help="random inputs for the check")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    w, h = ckpt.get("size", (360, 240))
    w, h = args.width or w, args.height or h
    model = build_model(width_factor=ckpt.get("width_factor", 4.0))
    model.load_state_dict(ckpt["model"])
    model.eval()

    class FullResOnly(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)[-1]

    net = FullResOnly(model) if args.full_res_only else model
    names = ["mask"] if args.full_res_only else OUTPUT_NAMES
    out_path = args.out or os.path.join(os.path.dirname(args.ckpt), "gatenet.onnx")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    dummy = torch.zeros(1, 3, h, w)
    torch.onnx.export(net, dummy, out_path, opset_version=args.opset,
                      input_names=["image"], output_names=names,
                      dynamo=False, do_constant_folding=True)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"exported {out_path}  ({size_mb:.2f} MB, opset {args.opset}, "
          f"input 1x3x{h}x{w}, {len(names)} output(s))")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed -> discrepancy check skipped", file=sys.stderr)
        return 0

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    worst = [0.0] * len(names)
    rng = np.random.default_rng(0)
    for _ in range(args.trials):
        x = rng.random((1, 3, h, w), dtype=np.float32)
        with torch.no_grad():
            ref = net(torch.from_numpy(x))
        ref = [ref] if torch.is_tensor(ref) else ref
        got = sess.run(None, {"image": x})
        for i, (a, b) in enumerate(zip(ref, got)):
            worst[i] = max(worst[i], float(np.abs(a.numpy() - b).max()))

    print(f"\nmax |torch - onnxruntime| over {args.trials} random inputs:")
    for n, d in zip(names, worst):
        print(f"  {n:<8} {d:.3e}")
    print(f"  {'WORST':<8} {max(worst):.3e}")
    if max(worst) > 1e-4:
        print("WARNING: discrepancy above 1e-4, inspect before trusting TensorRT output",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
