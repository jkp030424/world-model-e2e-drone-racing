"""Fisheye (equidistant / Kannala-Brandt) camera model and mounting transform.

Matches cv2.fisheye so that calibration output drops straight in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml

from .geometry import invert_transform, make_transform, rot_x, rot_y, rot_z


def intrinsics_from_fov(width: int, height: int, hfov_deg: float, vfov_deg: float
                        ) -> tuple[float, float, float, float]:
    """Equidistant fx, fy, cx, cy that reproduce the given FOV extents.

    Under r_px = f * theta the half-width maps to the half-FOV angle, so
    fx = (W/2) / theta_x_max. fx != fy is expected here; see
    config/camera_placeholder.yaml for why that is a red flag for real lenses.
    """
    fx = (width / 2.0) / math.radians(hfov_deg / 2.0)
    fy = (height / 2.0) / math.radians(vfov_deg / 2.0)
    return fx, fy, width / 2.0, height / 2.0


@dataclass
class FisheyeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: np.ndarray = field(default_factory=lambda: np.zeros(4))
    mount_pitch_up_deg: float = 0.0
    mount_roll_deg: float = 0.0
    mount_yaw_deg: float = 0.0
    mount_translation_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    name: str = "camera"
    calibrated: bool = False

    # ---------------- construction ----------------
    @classmethod
    def from_yaml(cls, path: str) -> "FisheyeCamera":
        with open(path) as f:
            cfg = yaml.safe_load(f)
        img, intr = cfg["image"], cfg["intrinsics"]
        mnt = cfg.get("mount", {})
        return cls(
            width=int(img["width"]), height=int(img["height"]),
            fx=float(intr["fx"]), fy=float(intr["fy"]),
            cx=float(intr["cx"]), cy=float(intr["cy"]),
            k=np.array([float(intr.get(f"k{i}", 0.0)) for i in (1, 2, 3, 4)]),
            mount_pitch_up_deg=float(mnt.get("pitch_up_deg", 0.0)),
            mount_roll_deg=float(mnt.get("roll_deg", 0.0)),
            mount_yaw_deg=float(mnt.get("yaw_deg", 0.0)),
            mount_translation_body=np.array(mnt.get("translation_body_m", [0.0, 0.0, 0.0]),
                                            dtype=np.float64),
            name=str(cfg.get("name", "camera")),
            calibrated=bool(cfg.get("calibrated", False)),
        )

    # ---------------- OpenCV interop ----------------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]])

    @property
    def D(self) -> np.ndarray:
        return self.k.reshape(4, 1)

    def scaled(self, width: int, height: int) -> "FisheyeCamera":
        """Intrinsics for a resized image (distortion coefficients are unitless)."""
        sx, sy = width / self.width, height / self.height
        return FisheyeCamera(width=width, height=height,
                             fx=self.fx * sx, fy=self.fy * sy,
                             cx=self.cx * sx, cy=self.cy * sy, k=self.k.copy(),
                             mount_pitch_up_deg=self.mount_pitch_up_deg,
                             mount_roll_deg=self.mount_roll_deg,
                             mount_yaw_deg=self.mount_yaw_deg,
                             mount_translation_body=self.mount_translation_body.copy(),
                             name=f"{self.name}@{width}x{height}", calibrated=self.calibrated)

    # ---------------- mounting ----------------
    @property
    def T_body_from_cam(self) -> np.ndarray:
        """Camera pose in the body frame.

        Base orientation (zero mount angles) sends camera +Z to body +X,
        camera +X to body -Y and camera +Y to body -Z. The mount rotation is
        then applied in the body frame; a positive pitch_up tilts the optical
        axis toward body +Z.
        """
        R_base = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])
        R_mount = (rot_z(math.radians(self.mount_yaw_deg))
                   @ rot_y(-math.radians(self.mount_pitch_up_deg))
                   @ rot_x(math.radians(self.mount_roll_deg)))
        return make_transform(R_mount @ R_base, self.mount_translation_body)

    def T_cam_from_world(self, T_world_from_body: np.ndarray) -> np.ndarray:
        return invert_transform(T_world_from_body @ self.T_body_from_cam)

    def T_world_from_cam(self, T_world_from_body: np.ndarray) -> np.ndarray:
        return T_world_from_body @ self.T_body_from_cam

    # ---------------- projection ----------------
    def project_cam(self, pts_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project Nx3 camera-frame points.

        Returns (uv Nx2, valid N bool). `valid` is False behind the camera.
        """
        p = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
        z = p[:, 2]
        valid = z > 1e-6
        zs = np.where(valid, z, 1.0)
        a, b = p[:, 0] / zs, p[:, 1] / zs
        r = np.hypot(a, b)
        theta = np.arctan(r)
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        scale = np.where(r > 1e-12, theta_d / np.where(r > 1e-12, r, 1.0), 1.0)
        u = self.fx * a * scale + self.cx
        v = self.fy * b * scale + self.cy
        return np.stack([u, v], axis=1), valid

    def project_world(self, pts_world: np.ndarray, T_cam_from_world: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        pc = (T_cam_from_world[:3, :3] @ p.T).T + T_cam_from_world[:3, 3]
        return self.project_cam(pc)

    def in_image(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        u, v = uv[:, 0], uv[:, 1]
        return ((u >= margin) & (u <= self.width - 1 - margin)
                & (v >= margin) & (v <= self.height - 1 - margin))

    def undistort_points(self, uv: np.ndarray) -> np.ndarray:
        """Pixels -> normalised pinhole coordinates (x/z, y/z). Nx2."""
        pts = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.fisheye.undistortPoints(pts, self.K, self.D)
        return out.reshape(-1, 2)

    def max_theta(self) -> float:
        """Largest incidence angle that still lands inside the image."""
        return float(math.hypot((self.width / 2.0) / self.fx * 1.0,
                                (self.height / 2.0) / self.fy * 1.0))
