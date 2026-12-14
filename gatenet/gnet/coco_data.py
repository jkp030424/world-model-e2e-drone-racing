"""Roboflow COCO-Segmentation reader + letterbox mask rasteriser for the real data.

Why this file exists next to gnet/dataset.py: dataset.py reads CVAT XML written by
make_synthetic.py. The real set comes out of Roboflow as COCO, with three things
that need handling and that I did not want to bolt onto the synthetic path:

  1. File names are rewritten to `<original>_png.rf.<32 hex>.jpg`. The clip
     identity lives in `<original>`, so `orig_name` peels the suffix back off.
     Note the images are JPEG now -- Roboflow re-encodes. The originals under
     data/frames/ are lossless PNG but they are NOT what was annotated, so this
     reader stays on the exported JPEGs (see TRAIN_V1.md).

  2. Category ids are not stable. This export has id 0 = "capstone-gatenet"
     (Roboflow inserts the project name as a supercategory placeholder),
     1 = gate_inner, 2 = gate_outer -- i.e. outer/inner are the reverse of the
     ids my own export_roboflow.py wrote. Everything here matches on the NAME.

  3. The target mask is the gate BORDER: union(gate_outer) minus
     union(gate_inner). Subtraction is global per image, not per parent, because
     COCO has nowhere to put the outer<->inner pairing. For two gates in one
     frame that is identical to the per-pair result unless one gate's inner
     polygon overlaps another gate's outer polygon, which cannot happen for
     physically separate gates.

Geometry: 1640x1232 is 1.3312:1, not quite 4:3 (1.3333), so scaling straight to
384x288 would stretch x by 0.16%. `letterbox` instead uses one uniform scale
(the smaller of the two) and pads, so a circle stays a circle. At 384x288 the
content is 383x288 with a single padded pixel column on the right.
"""

from __future__ import annotations

import json
import os
import re

import cv2
import numpy as np

CLIPS = ("bg", "blur", "g14", "g23", "track")
RF_SUFFIX = re.compile(r"^(?P<stem>.+?)_(?P<ext>png|jpg|jpeg)\.rf\.[0-9a-f]+\.(?:jpg|png)$")
# sampling-stage prefixes added by tools/labeling/{add_track,add_valid}.py
STAGE_PREFIX = re.compile(r"^(?:addv|add)_")


def orig_name(file_name: str) -> str:
    """`add_track_000847_png.rf.<hash>.jpg` -> `add_track_000847.png`."""
    m = RF_SUFFIX.match(os.path.basename(file_name))
    if not m:
        return os.path.basename(file_name)
    return f"{m.group('stem')}.{m.group('ext')}"


def clip_of(name: str) -> str:
    """Clip id from an original frame name, after dropping any stage prefix."""
    stem = STAGE_PREFIX.sub("", os.path.splitext(os.path.basename(name))[0])
    clip = stem.rsplit("_", 1)[0] if "_" in stem else stem
    if clip not in CLIPS:
        raise ValueError(f"{name}: clip {clip!r} is not one of {CLIPS}")
    return clip


# --------------------------------------------------------------------------- #
# letterbox
# --------------------------------------------------------------------------- #
def letterbox_params(src_wh: tuple[int, int], dst_wh: tuple[int, int]
                     ) -> tuple[float, int, int, int, int]:
    """(scale, off_x, off_y, content_w, content_h) for an aspect-preserving fit."""
    sw, sh = src_wh
    dw, dh = dst_wh
    s = min(dw / sw, dh / sh)
    cw, ch = int(round(sw * s)), int(round(sh * s))
    return s, (dw - cw) // 2, (dh - ch) // 2, cw, ch


def letterbox(img: np.ndarray, dst_wh: tuple[int, int],
              pad_value: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    s, ox, oy, cw, ch = letterbox_params((w, h), dst_wh)
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    small = cv2.resize(img, (cw, ch), interpolation=interp)
    dw, dh = dst_wh
    if (cw, ch) == (dw, dh):
        return small
    shape = (dh, dw) + img.shape[2:]
    out = np.full(shape, pad_value, dtype=img.dtype)
    out[oy:oy + ch, ox:ox + cw] = small
    return out


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
class Frame:
    """One annotated image: the two polygon lists plus bookkeeping."""

    __slots__ = ("file_name", "orig", "clip", "width", "height", "outer", "inner")

    def __init__(self, file_name: str, width: int, height: int,
                 outer: list[np.ndarray], inner: list[np.ndarray]):
        self.file_name = file_name
        self.orig = orig_name(file_name)
        self.clip = clip_of(self.orig)
        self.width = width
        self.height = height
        self.outer = outer
        self.inner = inner

    @property
    def is_null(self) -> bool:
        return not self.outer

    def __repr__(self) -> str:
        return (f"Frame({self.orig}, clip={self.clip}, "
                f"outer={len(self.outer)}, inner={len(self.inner)})")


def _polys(seg) -> list[np.ndarray]:
    """COCO segmentation -> list of (N,2) float arrays. RLE is refused loudly."""
    if isinstance(seg, dict):
        raise ValueError("RLE segmentation found; this reader only does polygons")
    out = []
    for ring in seg:
        a = np.asarray(ring, dtype=np.float64)
        if a.size < 6:          # fewer than 3 vertices cannot bound an area
            continue
        out.append(a.reshape(-1, 2))
    return out


def load_coco(path: str) -> list[Frame]:
    with open(path) as f:
        j = json.load(f)

    by_name = {c["name"]: c["id"] for c in j["categories"]}
    for want in ("gate_outer", "gate_inner"):
        if want not in by_name:
            raise KeyError(f"{path}: no category named {want!r}; "
                           f"found {sorted(by_name)}")
    id_outer, id_inner = by_name["gate_outer"], by_name["gate_inner"]

    frames: dict[int, Frame] = {}
    for im in j["images"]:
        frames[im["id"]] = Frame(im["file_name"], im["width"], im["height"], [], [])
    for a in j["annotations"]:
        fr = frames.get(a["image_id"])
        if fr is None:
            raise KeyError(f"{path}: annotation {a['id']} points at missing "
                           f"image_id {a['image_id']}")
        p = _polys(a["segmentation"])
        if a["category_id"] == id_outer:
            fr.outer += p
        elif a["category_id"] == id_inner:
            fr.inner += p
        # category 0 is Roboflow's supercategory placeholder and carries no shapes
    return sorted(frames.values(), key=lambda f: f.orig)


# --------------------------------------------------------------------------- #
# rasterisation
# --------------------------------------------------------------------------- #
def rasterise(fr: Frame, dst_wh: tuple[int, int], supersample: int = 4
              ) -> np.ndarray:
    """Border mask, float32 HxW in {0,1}, in the same letterbox frame as the image.

    Drawn at `supersample` times the target size and area-averaged back down, so
    a rim that lands between pixels still produces a solid line instead of a
    dotted one. Thresholded at 0.5 afterwards: a soft edge would be compared
    against a hard sigmoid at eval time and inflate the Dice denominator.
    """
    dw, dh = dst_wh
    s, ox, oy, _, _ = letterbox_params((fr.width, fr.height), dst_wh)
    S = max(1, int(supersample))
    big = np.zeros((dh * S, dw * S), dtype=np.uint8)

    def draw(polys, value):
        if not polys:
            return
        pts = [np.round((p * s + (ox, oy)) * S).astype(np.int32) for p in polys]
        cv2.fillPoly(big, pts, value)

    draw(fr.outer, 1)
    draw(fr.inner, 0)          # the hole: inner is cut back out of the union

    if S == 1:
        return big.astype(np.float32)
    soft = cv2.resize(big.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA)
    return (soft >= 0.5).astype(np.float32)


def rasterise_full(fr: Frame) -> np.ndarray:
    """Border mask at the original image resolution, uint8 {0,1}."""
    m = np.zeros((fr.height, fr.width), dtype=np.uint8)
    if fr.outer:
        cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in fr.outer], 1)
    if fr.inner:
        cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in fr.inner], 0)
    return m


__all__ = ["CLIPS", "Frame", "clip_of", "letterbox", "letterbox_params",
           "load_coco", "orig_name", "rasterise", "rasterise_full"]
