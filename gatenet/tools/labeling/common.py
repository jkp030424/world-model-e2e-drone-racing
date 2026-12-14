"""Shared pieces for the red-gate pre-labelling pipeline.

Scope note: this package prepares data for MANUAL correction in Roboflow. The
automatic labels are a starting point, not ground truth -- everything here is
tuned to be inspectable and conservative rather than clever.

NO UNDISTORTION happens anywhere in this package. Calibration does not exist
yet; see `undistort_pair()` at the bottom for the hook that gets switched on
once config/camera.yaml lands.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import unicodedata
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# project layout
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(ROOT, "data", "raw")
FRAME_DIR = os.path.join(ROOT, "data", "frames")
UPLOAD_DIR = os.path.join(ROOT, "data", "roboflow_upload")
REVIEW_DIR = os.path.join(ROOT, "data", "review")
INDEX_CSV = os.path.join(FRAME_DIR, "index.csv")
REPORT_CSV = os.path.join(ROOT, "data", "report.csv")
HSV_JSON = os.path.join(ROOT, "tools", "labeling", "hsv_config.json")

CLASSES = ["gate_outer", "gate_inner"]

# clip name -> (source basename or None if it must be found by elimination,
#               target sample count, has gates?)
CLIP_SPEC = {
    "bg":    {"source": "record_80fps.mp4",      "target": 40,  "has_gates": False},
    "blur":  {"source": "record_80fps_blur.mp4", "target": 50,  "has_gates": True},
    "g23":   {"source": "record_80fps_g23.mp4",  "target": 120, "has_gates": True},
    "g14":   {"source": "record_80fps_g14.mp4",  "target": 100, "has_gates": True},
    "track": {"source": None,                    "target": 200, "has_gates": True},
}

VALID_TAIL_FRACTION = 0.20   # last 20% of each clip's timeline is the valid split


def discover_sources(downloads: str) -> dict[str, str]:
    """Map clip name -> absolute source path.

    The Korean-named file is matched BY ELIMINATION, never by name. macOS stores
    it NFD-decomposed, so a literal string compare against an NFC string fails
    even though the two render identically. Globbing the prefix and removing the
    four known names sidesteps the normalisation question entirely.
    """
    found = sorted(glob.glob(os.path.join(os.path.expanduser(downloads),
                                          "record_80fps*.mp4")))
    if not found:
        raise FileNotFoundError(f"no record_80fps*.mp4 under {downloads}")
    named = {spec["source"]: clip for clip, spec in CLIP_SPEC.items() if spec["source"]}
    out: dict[str, str] = {}
    leftovers = []
    for path in found:
        base = os.path.basename(path)
        clip = named.get(base)
        if clip is not None:
            out[clip] = path
        else:
            leftovers.append(path)

    unassigned = [c for c, s in CLIP_SPEC.items() if s["source"] is None]
    if len(leftovers) == 1 and len(unassigned) == 1:
        out[unassigned[0]] = leftovers[0]
    elif leftovers or unassigned:
        pretty = [unicodedata.normalize("NFC", os.path.basename(p)) for p in leftovers]
        raise RuntimeError(
            f"cannot assign by elimination: leftovers={pretty}, unassigned={unassigned}")
    missing = set(CLIP_SPEC) - set(out)
    if missing:
        raise FileNotFoundError(f"missing source videos for {sorted(missing)}")
    return out


def probe(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    info["seconds"] = info["frames"] / info["fps"] if info["fps"] else 0.0
    return info


# --------------------------------------------------------------------------- #
# red mask
# --------------------------------------------------------------------------- #
@dataclass
class RedConfig:
    """HSV thresholds for the red gate frame.

    Red straddles the hue wraparound, so it needs TWO ranges. OpenCV packs hue
    into 0-179 (half-degrees), not 0-359.
    """
    h_lo_max: int = 10        # low band is [0, h_lo_max]
    h_hi_min: int = 170       # high band is [h_hi_min, 179]
    s_min: int = 90
    v_min: int = 60
    s_max: int = 255
    v_max: int = 255
    close_kernel: int = 5     # seal speckle holes inside the painted frame
    open_kernel: int = 3      # drop isolated noise pixels
    min_area_px: int = 1500   # discard components smaller than this (outer contours)
    min_hole_area_px: int = 800   # discard holes smaller than this

    def to_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "RedConfig":
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            return cls(**json.load(f))


def red_mask(bgr: np.ndarray, cfg: RedConfig) -> np.ndarray:
    """uint8 0/1 mask of red pixels, morphologically cleaned."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = cv2.inRange(hsv, (0, cfg.s_min, cfg.v_min),
                     (cfg.h_lo_max, cfg.s_max, cfg.v_max))
    hi = cv2.inRange(hsv, (cfg.h_hi_min, cfg.s_min, cfg.v_min),
                     (179, cfg.s_max, cfg.v_max))
    m = cv2.bitwise_or(lo, hi)
    if cfg.open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (cfg.open_kernel, cfg.open_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if cfg.close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (cfg.close_kernel, cfg.close_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return (m > 0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# mask -> polygons
# --------------------------------------------------------------------------- #
@dataclass
class Shape:
    cls: str                       # "gate_outer" | "gate_inner"
    points: np.ndarray             # (N,2) float32, image pixels
    area: float
    parent: int = -1               # index of the owning outer shape, for inners

    @property
    def n_points(self) -> int:
        return len(self.points)


@dataclass
class FrameLabel:
    clip: str
    frame_index: int
    filename: str
    width: int
    height: int
    shapes: list[Shape] = field(default_factory=list)
    mask_area: int = 0
    poly_iou: float = float("nan")

    @property
    def outers(self) -> list[Shape]:
        return [s for s in self.shapes if s.cls == "gate_outer"]

    @property
    def inners(self) -> list[Shape]:
        return [s for s in self.shapes if s.cls == "gate_inner"]


def simplify(contour: np.ndarray, eps_px: float) -> np.ndarray:
    """approxPolyDP with an ABSOLUTE pixel tolerance.

    Absolute, not a fraction of the perimeter: the gate edges are visibly curved
    by the wide-angle lens, and a perimeter-relative epsilon would collapse a
    large gate's curve into a straight line while over-sampling a small one.
    """
    c = contour.astype(np.float32).reshape(-1, 1, 2)
    return cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2)


def extract_shapes(mask: np.ndarray, cfg: RedConfig, eps_px: float = 1.5
                   ) -> list[Shape]:
    """RETR_CCOMP: level 0 contours are the red blobs, level 1 are their holes.

    A double gate (G2 over G3) legitimately produces ONE outer blob with TWO
    holes, because the two frames touch. That is kept as-is -- splitting it
    would be guessing where the seam is.
    """
    found = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours, hierarchy = found[-2], found[-1]
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]

    shapes: list[Shape] = []
    outer_slot: dict[int, int] = {}      # contour index -> index in `shapes`
    for i, c in enumerate(contours):
        if hierarchy[i][3] != -1:
            continue
        area = float(cv2.contourArea(c))
        if area < cfg.min_area_px:
            continue
        pts = simplify(c, eps_px)
        if len(pts) < 3:
            continue
        outer_slot[i] = len(shapes)
        shapes.append(Shape("gate_outer", pts.astype(np.float32), area))

    for i, c in enumerate(contours):
        parent = hierarchy[i][3]
        if parent == -1 or parent not in outer_slot:
            continue
        area = float(cv2.contourArea(c))
        if area < cfg.min_hole_area_px:
            continue
        pts = simplify(c, eps_px)
        if len(pts) < 3:
            continue
        shapes.append(Shape("gate_inner", pts.astype(np.float32), area,
                            parent=outer_slot[parent]))
    return shapes


def rasterise(shapes: list[Shape], h: int, w: int) -> np.ndarray:
    """Repaint the polygons back into a 0/1 mask (outer filled, inner cut out)."""
    out = np.zeros((h, w), np.uint8)
    for s in shapes:
        if s.cls != "gate_outer":
            continue
        cv2.fillPoly(out, [np.round(s.points).astype(np.int32)], 1)
    for s in shapes:
        if s.cls != "gate_inner":
            continue
        cv2.fillPoly(out, [np.round(s.points).astype(np.int32)], 0)
    return out


def ring_mask(shapes: list[Shape], h: int, w: int) -> np.ndarray:
    """The thing the network will actually learn: outer area MINUS inner area."""
    return rasterise(shapes, h, w)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


# --------------------------------------------------------------------------- #
# frame index
# --------------------------------------------------------------------------- #
INDEX_FIELDS = ["filename", "clip", "frame_index", "time_s", "split",
                "width", "height", "dedup_shift"]


def write_index(rows: list[dict], path: str = INDEX_CSV) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_index(path: str = INDEX_CSV) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["frame_index"] = int(r["frame_index"])
        r["width"] = int(r["width"])
        r["height"] = int(r["height"])
        r["time_s"] = float(r["time_s"])
        r["dedup_shift"] = int(r["dedup_shift"])
    return rows


def frame_path(clip: str, filename: str) -> str:
    return os.path.join(FRAME_DIR, clip, filename)


# --------------------------------------------------------------------------- #
# perceptual hash, for near-duplicate rejection
# --------------------------------------------------------------------------- #
def phash(img: np.ndarray, size: int = 8) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size * 4, size * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:size, :size]
    flat = d.flatten()[1:]
    return flat > np.median(flat)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


# --------------------------------------------------------------------------- #
# FUTURE: undistortion hook -- deliberately inert for now
# --------------------------------------------------------------------------- #
def load_camera(path: str | None = None):
    """Return (K, D, K_new) once config/camera.yaml exists, else None.

    Calibration has not been done yet, so every caller must handle None by
    leaving frames in raw lens coordinates. Do NOT invent intrinsics here --
    a wrong K silently warps the labels and nothing downstream would notice.
    """
    path = path or os.path.join(ROOT, "config", "camera.yaml")
    if not os.path.exists(path):
        return None
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    try:
        K = np.asarray(cfg["K"], dtype=np.float64).reshape(3, 3)
        D = np.asarray(cfg["D"], dtype=np.float64).reshape(-1, 1)
        K_new = np.asarray(cfg.get("K_new", cfg["K"]), dtype=np.float64).reshape(3, 3)
    except (KeyError, ValueError) as e:
        raise RuntimeError(f"{path} exists but is missing K/D/K_new: {e}")
    return K, D, K_new


def undistort_pair(image: np.ndarray, mask: np.ndarray | None, camera) -> tuple:
    """Undistort an image/mask pair consistently. No-op while `camera` is None.

    Image uses bilinear, mask uses NEAREST: interpolating a label mask invents
    fractional class membership along every edge, and the gate border is only a
    few pixels wide, so bilinear would blur it into the background.
    """
    if camera is None:
        return image, mask
    K, D, K_new = camera
    h, w = image.shape[:2]
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2)
    img_u = cv2.remap(image, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask_u = (cv2.remap(mask, map1, map2, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT) if mask is not None else None)
    return img_u, mask_u
