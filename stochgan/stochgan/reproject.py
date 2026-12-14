"""Real 1640x1232 gate mask -> the 64x64 the policy sees.

Not a resize. The policy is intrinsics-invariant because every image is mapped
onto one nominal pinhole (skydreamer_render.render: fx = fy = 25, cx = cy = 32
at 64x64). So we undistort the real mask and re-project it through that nominal
K. The real lens is wider horizontally than the nominal 104.4 deg square, so the
sides crop; the top and bottom rows are blanked to match the simulator exactly.

Every number comes from the camera yaml, so swapping in a calibration file is
the only change needed once one exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import yaml

FOCAL_RATIO = 25.0 / 64.0  # skydreamer_render.render.FOCAL_RATIO


def fov_valid(h: int, w: int, fov_deg: tuple[float, float],
              focal_ratio: float = FOCAL_RATIO) -> np.ndarray:
    """numpy twin of skydreamer_render.render.fov_valid (asserted equal in tests).

    `focal_ratio` defaults to the v0 nominal 25/64; v1 passes the value derived
    from the calibration, so the blanked rows match whichever camera is in play.
    """
    fx, fy, cx, cy = focal_ratio * w, focal_ratio * h, 0.5 * w, 0.5 * h
    v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    ok = (np.abs((u - cx) / fx) <= np.tan(np.radians(fov_deg[0]) / 2)) & (
        np.abs((v - cy) / fy) <= np.tan(np.radians(fov_deg[1]) / 2))
    return ok.astype(np.float32)


def distort(x: np.ndarray, y: np.ndarray, model: str, k: list[float]):
    """Ideal normalised ray -> distorted normalised image coords."""
    if model == "none":
        return x, y
    if model == "radtan":
        k1, k2, p1, p2, k3 = (list(k) + [0.0] * 5)[:5]
        r2 = x * x + y * y
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd
    if model == "fisheye":
        k1, k2, k3, k4 = (list(k) + [0.0] * 4)[:4]
        r = np.sqrt(x * x + y * y)
        th = np.arctan(r)
        th_d = th * (1 + k1 * th**2 + k2 * th**4 + k3 * th**6 + k4 * th**8)
        s = np.where(r < 1e-9, 1.0, th_d / np.maximum(r, 1e-9))
        return x * s, y * s
    raise ValueError(f"unknown distortion model {model!r}")


@dataclass
class Reprojector:
    size: int
    supersample: int
    threshold: float
    map_x: np.ndarray
    map_y: np.ndarray
    valid: np.ndarray       # (size, size) float32 letterbox
    blank_rows: int
    meta: dict

    def __call__(self, mask_full: np.ndarray) -> np.ndarray:
        """(H, W) uint8/bool full-res mask -> (size, size) uint8 in {0, 1}."""
        src = mask_full.astype(np.float32)
        hi = cv2.remap(src, self.map_x, self.map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        lo = cv2.resize(hi, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return ((lo * self.valid) > self.threshold).astype(np.uint8)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build(cfg: dict) -> Reprojector:
    r, nom, lb, smp = cfg["real"], cfg["nominal"], cfg["letterbox"], cfg["sampling"]
    W, H = int(r["width"]), int(r["height"])

    fx = r.get("fx")
    if fx is None:
        fx = (W / 2.0) / np.tan(np.radians(r["hfov_deg"]) / 2.0)
    fy = r.get("fy") or fx
    cx = r["cx"] if r.get("cx") is not None else W / 2.0
    cy = r["cy"] if r.get("cy") is not None else H / 2.0

    N, S = int(nom["size"]), int(smp["supersample"])
    f_nom = float(nom["focal_ratio"]) * N
    cx_nom, cy_nom = float(nom["cx_ratio"]) * N, float(nom["cy_ratio"]) * N

    # supersampled nominal pixel centres, in nominal pixel units
    M = N * S
    g = (np.arange(M, dtype=np.float32) + 0.5) / S
    u_nom, v_nom = np.meshgrid(g, g, indexing="xy")
    xn = (u_nom - cx_nom) / f_nom          # right
    yn = (v_nom - cy_nom) / f_nom          # down

    xd, yd = distort(xn, yn, cfg["real"]["distortion"]["model"],
                     cfg["real"]["distortion"]["coeffs"])
    map_x = (fx * xd + cx).astype(np.float32)
    map_y = (fy * yd + cy).astype(np.float32)

    if lb.get("blank_rows") is not None:
        valid = np.ones((N, N), np.float32)
        b = int(lb["blank_rows"])
        if b:
            valid[:b] = 0.0
            valid[-b:] = 0.0
        blank = b
    else:
        valid = fov_valid(N, N, tuple(lb["fov_deg"]), float(nom["focal_ratio"]))
        blank = int((valid[:, N // 2] == 0).sum() // 2)

    vfov = 2 * np.degrees(np.arctan((H / 2.0) / fy))
    hfov = 2 * np.degrees(np.arctan((W / 2.0) / fx))
    meta = {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
            "hfov_deg": float(hfov), "vfov_deg": float(vfov),
            "f_nominal": float(f_nom), "blank_rows": blank,
            "distortion": cfg["real"]["distortion"]["model"],
            "supersample": S, "threshold": float(smp["threshold"])}
    return Reprojector(N, S, float(smp["threshold"]), map_x, map_y, valid, blank, meta)


def from_yaml(path: str) -> Reprojector:
    return build(load_config(path))
