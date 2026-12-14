"""Gate map geometry and frame conventions.

Frames
------
world : X right, Y forward (room length), Z up.  Metres.
body  : X forward, Y left, Z up (FLU).  Drone attitude is R_z(yaw) R_y(pitch) R_x(roll).
camera: X right, Y down, Z forward (OpenCV optical).
gate  : X = gate right (seen from the approach side), Y = up (= world +Z),
        Z = -normal, i.e. pointing back at an approaching pilot.

A gate's `yaw_deg` is the direction of its pass-through normal, measured from
world +X, counter-clockwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import yaml


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Raw R_z(yaw) R_y(pitch) R_x(roll) for a body-FLU frame. Radians.

    CAREFUL: in FLU the body Y axis points LEFT, so by the right-hand rule a
    POSITIVE `pitch` here tilts the nose DOWN. Use attitude_matrix() for the
    intuitive nose-up-positive convention; it is the one the whole pipeline
    uses.
    """
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def attitude_matrix(roll: float, pitch_up: float, yaw: float) -> np.ndarray:
    """R_world_from_body with pitch POSITIVE = NOSE UP. Radians.

    Single source of truth for the attitude sign convention. A racing quad
    cruises nose-down, so the operating range "pitch -30..+10 deg" means mostly
    nose-down; combined with the +40 deg upward camera mount the optical axis
    then sits between +10 and +50 deg above horizontal.
    """
    return rot_z(yaw) @ rot_y(-pitch_up) @ rot_x(roll)


def matrix_to_attitude(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of attitude_matrix: (roll, pitch_up, yaw) in radians."""
    roll, pitch, yaw = matrix_to_rpy(R)
    return roll, -pitch, yaw


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    if abs(R[2, 0]) < 0.999999:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return roll, pitch, yaw


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angle between two rotations, in degrees."""
    c = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


@dataclass
class Gate:
    id: int
    x: float
    y: float
    z: float
    yaw_deg: float
    outer_size: float
    inner_size: float

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def normal(self) -> np.ndarray:
        a = math.radians(self.yaw_deg)
        return np.array([math.cos(a), math.sin(a), 0.0])

    @property
    def right(self) -> np.ndarray:
        """In-plane horizontal axis: the pilot's right when passing through."""
        return np.cross(self.normal, np.array([0.0, 0.0, 1.0]))

    @property
    def up(self) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0])

    @property
    def T_world_from_gate(self) -> np.ndarray:
        R = np.column_stack([self.right, self.up, -self.normal])
        return make_transform(R, self.center)

    def corners_3d(self, which: str = "inner") -> np.ndarray:
        """4x3 corner positions, ordered top-left -> clockwise as seen by a
        pilot approaching the gate from its -normal side."""
        s = (self.inner_size if which == "inner" else self.outer_size) / 2.0
        c, r, u = self.center, self.right, self.up
        return np.stack([c - s * r + s * u,
                         c + s * r + s * u,
                         c + s * r - s * u,
                         c - s * r - s * u])

    def object_points(self, which: str = "inner") -> np.ndarray:
        """4x3 corner positions in the GATE frame, same order as corners_3d.
        Suitable as objectPoints for cv2.SOLVEPNP_IPPE_SQUARE."""
        s = (self.inner_size if which == "inner" else self.outer_size) / 2.0
        return np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]])

    def ring_polygon_3d(self, which: str = "inner", subdiv: int = 1) -> np.ndarray:
        """Closed square outline with `subdiv` segments per edge. (4*subdiv)x3.

        Straight 3D edges map to curves under a fisheye lens, so edges must be
        subdivided before projecting if the polygon is used as a mask outline.
        """
        c4 = self.corners_3d(which)
        pts = []
        for i in range(4):
            a, b = c4[i], c4[(i + 1) % 4]
            for k in range(subdiv):
                pts.append(a + (b - a) * (k / subdiv))
        return np.asarray(pts)


@dataclass
class Room:
    origin_x: float
    origin_y: float
    width: float
    length: float
    height: float

    @property
    def x_range(self) -> tuple[float, float]:
        return self.origin_x, self.origin_x + self.width

    @property
    def y_range(self) -> tuple[float, float]:
        return self.origin_y, self.origin_y + self.length


@dataclass
class GateMap:
    room: Room
    gates: list[Gate]

    def by_id(self, gate_id: int) -> Gate:
        for g in self.gates:
            if g.id == gate_id:
                return g
        raise KeyError(f"no gate with id {gate_id}")

    @property
    def ids(self) -> list[int]:
        return [g.id for g in self.gates]


def load_gate_map(path: str) -> GateMap:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    outer = float(cfg["gate"]["outer_size"])
    inner = float(cfg["gate"]["inner_size"])
    gates = [Gate(id=int(g["id"]), x=float(g["x"]), y=float(g["y"]), z=float(g["z"]),
                  yaw_deg=float(g["yaw_deg"]), outer_size=outer, inner_size=inner)
             for g in cfg["gates"]]
    return GateMap(room=Room(**cfg["room"]), gates=gates)


def sort_corners_image(pts: np.ndarray) -> np.ndarray:
    """Order 4 image-space points top-left first, then clockwise.

    Image y grows downward, so increasing atan2 angle about the centroid is
    clockwise on screen. The starting corner is the one whose bearing from the
    centroid is closest to up-left (-135 deg).

    Picking the start by min(x + y) looks equivalent but is not: that measures
    distance along the image diagonal and is biased by the quad's aspect ratio,
    so a tall quad under moderate roll hands back the top-RIGHT corner. Bearing
    is scale-normalised per corner and stays correct for any apparent rotation
    below 45 deg, which covers the +-30 deg roll envelope.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    p = pts[np.argsort(ang)]
    ang = np.sort(ang)
    target = -3.0 * math.pi / 4.0
    diff = np.abs((ang - target + math.pi) % (2 * math.pi) - math.pi)
    return np.roll(p, -int(np.argmin(diff)), axis=0)
