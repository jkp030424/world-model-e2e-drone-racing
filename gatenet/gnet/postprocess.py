"""Mask -> inner-hole quads -> gate ID -> PnP.

This is the REFERENCE / VALIDATION implementation. The flight stack uses its
own PnP; see INTERFACE.md for the contract between this module and that one.

Why holes and not outer contours
--------------------------------
Gate 2 sits directly on top of gate 3. When both are visible their outer
borders touch, so RETR_CCOMP returns ONE outer contour covering a 1.5 x 3.0 m
double frame. The two inner openings, however, stay separate. So we always use
the level-1 (hole) contours and ignore the level-0 outer boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import FisheyeCamera
from .geometry import (Gate, GateMap, invert_transform, make_transform,
                       rotation_angle_deg, sort_corners_image)


@dataclass
class HoleDetection:
    """One candidate gate opening found in a predicted mask."""
    contour: np.ndarray                    # Nx2 float, mask pixel coords
    centroid: np.ndarray                   # (2,)
    area: float
    corners: np.ndarray | None = None      # 4x2, top-left then clockwise
    touches_border: bool = False
    n_approx: int = 0
    gate_id: int | None = None
    # filled in by PnP
    T_world_from_cam: np.ndarray | None = None
    reproj_px: float = float("nan")
    rejected: str | None = None            # reason string if discarded

    @property
    def has_corners(self) -> bool:
        return self.corners is not None


@dataclass
class PostprocessConfig:
    threshold: float = 0.5
    min_hole_area_px: float = 25.0
    approx_eps_fracs: tuple[float, ...] = (0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10)
    border_margin_px: int = 1
    close_kernel: int = 3          # morphological closing to seal 1-px border gaps
    max_match_px: float = 80.0     # gate-ID match gate in mask pixels
    max_prior_offset_m: float = 1.0
    min_reproj_px: float = 1e9     # accept any reprojection error by default


# --------------------------------------------------------------------------- #
# step 1: mask -> holes -> quads
# --------------------------------------------------------------------------- #
def _touches_border(contour: np.ndarray, w: int, h: int, margin: int) -> bool:
    x, y = contour[:, 0], contour[:, 1]
    return bool((x <= margin).any() or (y <= margin).any()
                or (x >= w - 1 - margin).any() or (y >= h - 1 - margin).any())


def _to_quad(contour: np.ndarray, eps_fracs) -> tuple[np.ndarray | None, int]:
    """approxPolyDP sweep until the polygon has 4 vertices."""
    peri = cv2.arcLength(contour.astype(np.float32).reshape(-1, 1, 2), True)
    best_n = 0
    for frac in eps_fracs:
        approx = cv2.approxPolyDP(contour.astype(np.float32).reshape(-1, 1, 2),
                                  frac * peri, True)
        n = len(approx)
        best_n = n if best_n == 0 else best_n
        if n == 4:
            return sort_corners_image(approx.reshape(4, 2)), 4
    return None, best_n


def find_hole_quads(mask: np.ndarray, cfg: PostprocessConfig | None = None
                    ) -> list[HoleDetection]:
    """`mask` is the predicted border probability map (HxW float) or a binary map."""
    cfg = cfg or PostprocessConfig()
    if mask.dtype != np.uint8:
        binary = (mask > cfg.threshold).astype(np.uint8)
    else:
        binary = (mask > 0).astype(np.uint8)
    h, w = binary.shape[:2]

    if cfg.close_kernel and cfg.close_kernel > 1:
        k = np.ones((cfg.close_kernel, cfg.close_kernel), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

    found = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours, hierarchy = found[-2], found[-1]
    out: list[HoleDetection] = []
    if hierarchy is None:
        return out
    hierarchy = hierarchy.reshape(-1, 4)

    for i, cnt in enumerate(contours):
        if hierarchy[i][3] == -1:       # level 0 == outer boundary, skip
            continue
        c = cnt.reshape(-1, 2).astype(np.float64)
        area = float(cv2.contourArea(cnt))
        if area < cfg.min_hole_area_px:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 0:
            continue
        centroid = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        touches = _touches_border(c, w, h, cfg.border_margin_px)
        quad, n_approx = _to_quad(c, cfg.approx_eps_fracs)
        out.append(HoleDetection(contour=c, centroid=centroid, area=area,
                                 corners=quad, touches_border=touches,
                                 n_approx=n_approx))
    out.sort(key=lambda d: -d.area)
    return out


# --------------------------------------------------------------------------- #
# step 2: gate ID assignment from a prior pose
# --------------------------------------------------------------------------- #
def project_gate_centres(gate_map: GateMap, camera: FisheyeCamera,
                         T_world_from_body: np.ndarray
                         ) -> dict[int, tuple[np.ndarray, float]]:
    """gate_id -> (uv of the inner-square centre, distance in m). Only gates in view."""
    T_cw = camera.T_cam_from_world(T_world_from_body)
    out: dict[int, tuple[np.ndarray, float]] = {}
    cam_pos = camera.T_world_from_cam(T_world_from_body)[:3, 3]
    for g in gate_map.gates:
        uv, valid = camera.project_world(g.center.reshape(1, 3), T_cw)
        if not valid[0]:
            continue
        out[g.id] = (uv[0], float(np.linalg.norm(g.center - cam_pos)))
    return out


def assign_gate_ids(detections: list[HoleDetection], gate_map: GateMap,
                    camera: FisheyeCamera, T_world_from_body_prior: np.ndarray,
                    cfg: PostprocessConfig | None = None) -> list[HoleDetection]:
    """Greedy nearest-neighbour matching of detections to projected gate centres.

    The G2/G3 stack is disambiguated explicitly: if both end up matched, the
    detection that is HIGHER on screen (smaller v) is gate 2, because gate 2 is
    mounted above gate 3 and the camera is never inverted.
    """
    cfg = cfg or PostprocessConfig()
    proj = project_gate_centres(gate_map, camera, T_world_from_body_prior)
    for d in detections:
        d.gate_id = None
    if not proj or not detections:
        return detections

    pairs = []
    for di, d in enumerate(detections):
        for gid, (uv, _) in proj.items():
            dist = float(np.linalg.norm(d.centroid - uv))
            if dist <= cfg.max_match_px:
                pairs.append((dist, di, gid))
    pairs.sort()
    used_d, used_g = set(), set()
    for dist, di, gid in pairs:
        if di in used_d or gid in used_g:
            continue
        detections[di].gate_id = gid
        used_d.add(di)
        used_g.add(gid)

    # G2 above G3 rule takes precedence over raw pixel distance.
    stack = [d for d in detections if d.gate_id in (2, 3)]
    if len(stack) == 2:
        upper, lower = sorted(stack, key=lambda d: d.centroid[1])
        upper.gate_id, lower.gate_id = 2, 3
    return detections


# --------------------------------------------------------------------------- #
# step 3: PnP on the inner square
# --------------------------------------------------------------------------- #
def canonical_object_points(gate: Gate) -> np.ndarray:
    """The ONLY object-point order cv2.SOLVEPNP_IPPE_SQUARE accepts.

    OpenCV hard-codes the square's layout for this flag:
        p0 = (-a, +a, 0), p1 = (+a, +a, 0), p2 = (+a, -a, 0), p3 = (-a, -a, 0)
    Permuting the object array to express a different correspondence does NOT
    work -- the flag ignores the ordering you pass and silently returns a wrong
    pose (observed: ~200 px reprojection error). The correspondence must be
    expressed by permuting the IMAGE points instead.

    This order matches gate.corners_3d(): TL, TR, BR, BL as seen from the
    gate's approach side.
    """
    s = gate.inner_size / 2.0
    return np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]])


def camera_behind_gate(gate: Gate, cam_pos_world: np.ndarray) -> bool:
    """True when the camera is on the far side of the gate plane (+normal side)."""
    return float(np.dot(cam_pos_world - gate.center, gate.normal)) > 0.0


def order_corners_by_prior(corners_px: np.ndarray, gate: Gate, camera: FisheyeCamera,
                           T_world_from_body_prior: np.ndarray) -> np.ndarray | None:
    """Permute detected corners into canonical (TL, TR, BR, BL) gate order.

    Uses the prior pose to project the gate's 4 known 3D corners, then picks
    whichever of the 8 square-consistent orderings is closest to that
    projection. This resolves BOTH ambiguities at once -- the 90 deg rotational
    symmetry of a square and the mirror flip when the gate is seen from behind
    -- which reprojection error alone cannot do, because a square rotated by
    90 deg in its own plane reprojects identically.

    Scoring whole orderings rather than matching each corner to its individual
    nearest neighbour matters: under a realistic prior (~15 cm, ~3 deg off) the
    per-corner argmin frequently sends two projected corners to the same
    detected corner and the result is not a permutation at all, so that version
    discarded roughly a fifth of otherwise good detections.

    Returns None only if the gate does not project in front of the camera.
    """
    T_cw = camera.T_cam_from_world(T_world_from_body_prior)
    proj, valid = camera.project_world(gate.corners_3d("inner"), T_cw)
    if not valid.all():
        return None
    pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    cands = _candidate_orders(pts)
    costs = [float(np.linalg.norm(c - proj, axis=1).sum()) for c in cands]
    return cands[int(np.argmin(costs))]


def _candidate_orders(pts: np.ndarray) -> list[np.ndarray]:
    """All 8 orderings consistent with a clockwise/counter-clockwise square."""
    out = []
    for flip in (False, True):
        base = pts[::-1] if flip else pts
        for r in range(4):
            out.append(np.roll(base, -r, axis=0))
    return out


def _pnp_once(cand: np.ndarray, obj: np.ndarray, gate: Gate, camera: FisheyeCamera):
    norm = camera.undistort_points(cand).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj.reshape(4, 1, 3), norm.reshape(4, 1, 2),
                                  np.eye(3), np.zeros((1, 5)),
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or tvec[2, 0] <= 0:
        return None, float("inf")
    proj, _ = cv2.fisheye.projectPoints(obj.reshape(1, 4, 3), rvec, tvec,
                                        camera.K, camera.D)
    err = float(np.linalg.norm(proj.reshape(4, 2) - cand, axis=1).mean())
    R, _ = cv2.Rodrigues(rvec)
    T_world_from_cam = gate.T_world_from_gate @ invert_transform(
        make_transform(R, tvec.reshape(3)))
    return T_world_from_cam, err


def solve_gate_pnp(corners_px: np.ndarray, gate: Gate, camera: FisheyeCamera,
                   search_orders: bool = False, room=None
                   ) -> tuple[np.ndarray | None, float]:
    """Camera pose in world from one gate's 4 inner corners.

    `corners_px` are 4x2 pixel coordinates at the camera's NATIVE resolution,
    already permuted into canonical gate order (use order_corners_by_prior).
    Returns (T_world_from_cam, mean reprojection error in px).

    Corners are mapped to normalised pinhole rays with
    cv2.fisheye.undistortPoints, then solvePnP runs with K = I and zero
    distortion using SOLVEPNP_IPPE_SQUARE on the 1.2 m inner square.

    REPROJECTION ERROR CANNOT VALIDATE THIS FIT. Four corners of a planar
    square give 8 constraints and the square-to-quad homography already has
    8 DOF, so EVERY one of the 8 possible corner orderings reprojects with
    ~0.000 px error while giving camera positions metres apart (measured: up to
    13 m). Corner order must come from outside the fit -- normally the prior
    pose, via order_corners_by_prior.

    `search_orders=True` is a best-effort fallback for when no prior exists. It
    keeps orderings whose implied camera sits inside the room and then prefers
    the most level one. The 90 deg rotations are separated by levelness (valid
    because airframe roll is within +-30 deg), but the MIRROR flip leaves
    levelness unchanged and is only broken by the room test -- so a gate near
    the room centre can still come out mirrored. Use a prior when you can.
    """
    pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    obj = canonical_object_points(gate)

    if not search_orders:
        return _pnp_once(pts, obj, gate, camera)

    scored = []
    for cand in _candidate_orders(pts):
        T, err = _pnp_once(cand, obj, gate, camera)
        if T is None:
            continue
        p = T[:3, 3]
        inside = True
        if room is not None:
            (x0, x1), (y0, y1) = room.x_range, room.y_range
            inside = bool(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and 0.0 <= p[2] <= room.height)
        up_z = float((T[:3, :3] @ np.array([0.0, -1.0, 0.0])) @ np.array([0.0, 0.0, 1.0]))
        scored.append((0 if inside else 1, -up_z, T, err))
    if not scored:
        return None, float("inf")
    scored.sort(key=lambda s: (s[0], s[1]))
    return scored[0][2], scored[0][3]


def estimate_poses(mask: np.ndarray, gate_map: GateMap, camera: FisheyeCamera,
                   T_world_from_body_prior: np.ndarray | None = None,
                   cfg: PostprocessConfig | None = None,
                   mask_is_native_res: bool = False) -> list[HoleDetection]:
    """Full chain for one frame.

    `mask` may be at the network's working resolution; corner pixel coordinates
    are rescaled to the camera's native resolution before PnP unless
    `mask_is_native_res` is True.
    """
    cfg = cfg or PostprocessConfig()
    dets = find_hole_quads(mask, cfg)
    if T_world_from_body_prior is not None:
        mh, mw = mask.shape[:2]
        cam_mask = camera if mask_is_native_res else camera.scaled(mw, mh)
        assign_gate_ids(dets, gate_map, cam_mask, T_world_from_body_prior, cfg)

    mh, mw = mask.shape[:2]
    sx, sy = camera.width / mw, camera.height / mh
    prior_cam_pos = None
    if T_world_from_body_prior is not None:
        prior_cam_pos = camera.T_world_from_cam(T_world_from_body_prior)[:3, 3]

    for d in dets:
        if d.gate_id is None:
            d.rejected = "unmatched"
            continue
        if d.corners is None:
            d.rejected = "no_corners"
            continue
        gate = gate_map.by_id(d.gate_id)
        corners_native = d.corners * np.array([sx, sy]) if not mask_is_native_res else d.corners

        if T_world_from_body_prior is not None:
            ordered = order_corners_by_prior(corners_native, gate, camera,
                                             T_world_from_body_prior)
            if ordered is None:
                d.rejected = "corner_order_ambiguous"
                continue
            T, err = solve_gate_pnp(ordered, gate, camera, search_orders=False)
        else:
            T, err = solve_gate_pnp(corners_native, gate, camera, search_orders=True,
                                    room=gate_map.room)

        if T is None:
            d.rejected = "pnp_failed"
            continue
        d.T_world_from_cam, d.reproj_px = T, err
        if prior_cam_pos is not None:
            offset = float(np.linalg.norm(T[:3, 3] - prior_cam_pos))
            if offset > cfg.max_prior_offset_m:
                d.rejected = f"prior_offset_{offset:.2f}m"
    return dets


def body_pose_from_cam(T_world_from_cam: np.ndarray, camera: FisheyeCamera) -> np.ndarray:
    return T_world_from_cam @ invert_transform(camera.T_body_from_cam)


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """(position error in metres, rotation error in degrees)."""
    return (float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3])),
            rotation_angle_deg(T_est[:3, :3], T_gt[:3, :3]))


@dataclass
class FrameResult:
    """Aggregated per-frame postprocessing outcome, for reporting."""
    name: str = ""
    detections: list[HoleDetection] = field(default_factory=list)

    @property
    def n_holes(self) -> int:
        return len(self.detections)

    @property
    def n_no_corners(self) -> int:
        return sum(1 for d in self.detections if d.corners is None)

    @property
    def n_clipped_no_corners(self) -> int:
        return sum(1 for d in self.detections if d.corners is None and d.touches_border)
