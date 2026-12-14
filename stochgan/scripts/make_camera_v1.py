"""Derive configs/camera_v1.yaml from a ROS camera_calibration yaml.

v0 used the simulator's own camera settings (2 rad horizontal on a 720x480
pinhole -> 114.6 x 92.15 deg) as if they described the real lens. They do not.
The real CSI camera in 1640x1232 mode is far narrower, so v0's real masks were
shrunk by fx_real / fx_assumed ~ 2.43x relative to the simulator. Everything
here is computed from the calibration instead of assumed.

Two angles matter and they are not the same thing:

  real FOV      the undistorted field of view whose projection still lands
                inside the 1640x1232 sensor. Found by bisection on the actual
                plumb_bob model rather than from atan(cx/fx), because the
                distortion moves the frame edge by a degree or so.
  nominal FOV   what the 64x64 the policy sees will cover. Pulled `margin_deg`
                inside the real FOV so the outermost ring of pixels -- where
                the distortion fit is least constrained and the undistort map
                is extrapolating -- never reaches the output.

The vertical axis gets the same margin, then the rows that fall outside the
vertical FOV are blanked, exactly as the simulator blanks them, so neither
domain can use the border as a tell.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan.reproject import distort           # noqa: E402


def read_calib(path: str) -> dict:
    c = yaml.safe_load(open(path))["camera"]["calibration"]
    K = np.array(c["camera_matrix"]["data"], float).reshape(3, 3)
    return {"width": int(c["image_width"]), "height": int(c["image_height"]),
            "fx": float(K[0, 0]), "fy": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "coeffs": [float(v) for v in c["distortion_coefficients"]["data"]]}


def half_angle(cal: dict, dx: float, dy: float, model: str) -> float:
    """Largest undistorted half-angle along (dx, dy) that still lands in-frame."""
    W, H = cal["width"], cal["height"]

    def inside(t):
        xd, yd = distort(np.array([t * dx]), np.array([t * dy]), model, cal["coeffs"])
        u, v = cal["fx"] * xd[0] + cal["cx"], cal["fy"] * yd[0] + cal["cy"]
        return 0.0 <= u <= W - 1 and 0.0 <= v <= H - 1

    lo, hi = 0.0, 4.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if inside(mid) else (lo, mid)
    return float(np.degrees(np.arctan(lo)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="configs/csi_1640x1232.yaml")
    ap.add_argument("--model", default="radtan", help="plumb_bob == radtan")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--margin-deg", type=float, default=1.0,
                    help="total degrees trimmed off each axis of the real FOV")
    ap.add_argument("--supersample", type=int, default=8)
    ap.add_argument("--out", default="configs/camera_v1.yaml")
    a = ap.parse_args()

    cal = read_calib(a.calib)
    hl = half_angle(cal, -1, 0, a.model)
    hr = half_angle(cal, +1, 0, a.model)
    vu = half_angle(cal, 0, -1, a.model)
    vd = half_angle(cal, 0, +1, a.model)

    # the nominal camera is centred (cx = cy = size/2), so only the symmetric
    # part of an off-centre real FOV is usable
    hfov_real, vfov_real = 2 * min(hl, hr), 2 * min(vu, vd)
    hfov_nom = hfov_real - a.margin_deg
    vfov_nom = vfov_real - a.margin_deg

    N = a.size
    f = (N / 2.0) / np.tan(np.radians(hfov_nom) / 2.0)
    half_valid = f * np.tan(np.radians(vfov_nom) / 2.0)
    blank_rows = int(round(N / 2.0 - half_valid))

    print(f"calibration {a.calib}")
    print(f"  K  fx {cal['fx']:.2f}  fy {cal['fy']:.2f}  "
          f"cx {cal['cx']:.2f}  cy {cal['cy']:.2f}  ({cal['width']}x{cal['height']})")
    print(f"  D  {cal['coeffs']}")
    print(f"\nreal FOV after undistortion (half-angles):")
    print(f"  left {hl:.2f}  right {hr:.2f}  up {vu:.2f}  down {vd:.2f}")
    print(f"  symmetric usable: {hfov_real:.2f} x {vfov_real:.2f} deg")
    print(f"\nnominal 64x64 camera ({a.margin_deg:.1f} deg margin):")
    print(f"  fov        {hfov_nom:.2f} x {vfov_nom:.2f} deg")
    print(f"  fx = fy    {f:.4f}   (focal_ratio {f / N:.6f}, v0 was 0.390625)")
    print(f"  cx = cy    {N / 2:.1f}")
    print(f"  blank rows {blank_rows} top and bottom "
          f"-> {N - 2 * blank_rows} valid rows")
    print(f"  scale vs v0 nominal: {f / 25.0:.3f}x")

    cfg = {
        "_derived_from": {"calibration": a.calib, "script": "scripts/make_camera_v1.py",
                          "margin_deg": a.margin_deg,
                          "real_fov_deg": [round(hfov_real, 4), round(vfov_real, 4)],
                          "real_half_angles_deg": {"left": round(hl, 4), "right": round(hr, 4),
                                                   "up": round(vu, 4), "down": round(vd, 4)}},
        "real": {"width": cal["width"], "height": cal["height"],
                 "hfov_deg": None,
                 "fx": cal["fx"], "fy": cal["fy"], "cx": cal["cx"], "cy": cal["cy"],
                 "distortion": {"model": a.model, "coeffs": cal["coeffs"]}},
        "nominal": {"size": N, "focal_ratio": float(f / N),
                    "cx_ratio": 0.5, "cy_ratio": 0.5,
                    "fov_deg": [round(hfov_nom, 4), round(vfov_nom, 4)]},
        "letterbox": {"fov_deg": [round(hfov_nom, 4), round(vfov_nom, 4)],
                      "blank_rows": blank_rows},
        "sampling": {"supersample": a.supersample, "threshold": 0.5},
    }
    with open(a.out, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
