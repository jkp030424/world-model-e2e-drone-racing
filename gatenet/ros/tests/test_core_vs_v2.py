#!/usr/bin/env python
"""Check the ROS-free core of gatenet_node against handoff_boseong_v2 (no ROS needed).

    python tests/test_core_vs_v2.py                       # vs samples/expected_64 (v2 output)
    python tests/test_core_vs_v2.py --v2 ../handoff_boseong_v2   # also vs v2 pipeline run live
    python tests/test_core_vs_v2.py --engine <.plan>      # on the Jetson: TensorRT backend

Checks
  1 remap npz == gatenet_K.yaml + calibration (core.check_remap)
  2 core.process(1640x1232 jpg) 64x64 == samples/expected_64/*.png, pixel exact
  3 topic path: sensor_msgs-style rgb8 / bgra8 buffers of the same frame give the same mask
  4 topic path: a 320x240 INTER_AREA frame (what a 320x240 camera topic carries) gives the same mask
  5 (--v2) handoff_boseong_v2 pipeline.frame_to_64 with the same backend gives the same mask
  6 LatestSlot keeps only the newest frame; gst pipeline string keeps v2's elements
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(HERE, "gatenet_ros")
sys.path.insert(0, PKG)
from gatenet_ros import core                     # noqa: E402

CFG = os.path.join(PKG, "configs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=os.path.join(HERE, "samples"))
    ap.add_argument("--engine", default="")
    ap.add_argument("--v2", default="")
    a = ap.parse_args()
    res = {}

    rep = core.check_remap(os.path.join(CFG, "remap_320x240.npz"), os.path.join(CFG, "gatenet_K.yaml"))
    res["1_remap_max_diff_px"] = rep["max_map_diff_px"]

    backend = core.make_backend(a.engine or None, os.path.join(CFG, "gatenet_240x320.onnx"))
    net = core.GateNetCore(os.path.join(CFG, "remap_320x240.npz"), backend)

    v2 = None
    if a.v2:
        sys.path.insert(0, os.path.abspath(a.v2))
        from gatenet_rt import pipeline as V2                      # the v2 bundle's own copy
        v2 = (V2, V2.Undistort(os.path.join(a.v2, "configs", "remap_320x240.npz")))

    rows, ok_all = [], True
    for f in sorted(glob.glob(os.path.join(a.samples, "images", "*.jpg"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f)
        exp = cv2.imread(os.path.join(a.samples, "expected_64", name + ".png"), cv2.IMREAD_GRAYSCALE)
        r = net.process(img)
        d_exp = int((r.mask64 != exp).sum())
        # topic path: rgb8 and bgra8 buffers with row padding
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        pad = np.zeros((h, w * 3 + 8), np.uint8)
        pad[:, :w * 3] = rgb.reshape(h, -1)
        m_rgb = net.process(core.image_to_bgr("rgb8", h, w, w * 3 + 8, pad.tobytes())).mask64
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        m_bgra = net.process(core.image_to_bgr("bgra8", h, w, w * 4, bgra.tobytes())).mask64
        small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        assert core.input_size_ok(240, 320) and core.input_size_ok(1232, 1640)
        m_small = net.process(core.image_to_bgr("bgr8", 240, 320, 960, small.tobytes())).mask64
        row = {"file": name, "gate_px64": int((exp > 0).sum()), "diff_vs_expected64": d_exp,
               "diff_rgb8": int((m_rgb != r.mask64).sum()), "diff_bgra8": int((m_bgra != r.mask64).sum()),
               "diff_320x240_input": int((m_small != r.mask64).sum()),
               "mask64_values": sorted(np.unique(r.mask64).tolist()),
               "mask_full_shape": list(r.mask_full.shape), "infer_ms": round(r.infer_ms, 2)}
        if v2 is not None:
            V2, und = v2
            m64, _, _ = V2.frame_to_64(img, und, backend)
            row["diff_vs_v2_live"] = int((m64 != r.mask64).sum())
        ok = all(row[k] == 0 for k in row if k.startswith("diff")) and set(row["mask64_values"]) <= {0, 255}
        ok_all &= ok
        rows.append(row)
        print(("OK  " if ok else "FAIL"), json.dumps(row))
    res["frames"] = len(rows)

    s = core.LatestSlot()
    for i in range(5):
        s.put(i)
    assert s.get() == 4 and s.dropped == 4 and s.get(0.01) is None
    g = core.gst_pipeline_string(0, 4.0, 30, 1, 2.0)
    for must in ("nvarguscamerasrc", 'exposuretimerange="4000000 4000000"', 'gainrange="2.0 2.0"',
                 "aelock=true", "width=1640,height=1232", "nvvidconv interpolation-method=1",
                 "width=320,height=240", "appsink name=sink", "drop=1 max-buffers=1"):
        assert must in g, (must, g)
    res["6_slot_and_gst_string"] = "ok"
    res["all_pixel_exact"] = bool(ok_all)
    res["backend"] = backend.info
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
