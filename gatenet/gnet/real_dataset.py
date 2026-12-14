"""Dataset, augmentation and clip-balanced sampling for the real Roboflow set.

Three things here are deliberate and worth reading before changing them.

GEOMETRY IS ONE MATRIX. zoom, translate, rotate and flip are composed into a
single 3x3 `M` that maps original-image pixels to the 384x288 output. The IMAGE
is produced by crop -> INTER_AREA resize -> warpAffine(rotation only); the MASK
is never resampled at all, its polygons are pushed through `M` and rasterised
once at 4x supersampling. Resampling a mask twice rounds the rim thinner each
time, and the rim is the entire target.

NO MIRRORED BORDER. The rotation crop is enlarged by |cos t| + |sin t| first, so
a +-15 deg rotation normally consumes real pixels instead of inventing corners.
Where the enlarged window runs off the image edge the leftover is filled with
black, NOT BORDER_REFLECT_101: reflecting would paste a mirror image of a gate
into a corner where the mask says 0, which trains the net to ignore gates.

ZOOM CROPS AT FULL RESOLUTION. "up to 2x, to imitate a close approach" only
means anything if the crop is taken from the 1640x1232 original and then
downscaled. Zooming a 384x288 image 2x would just blur it, and the net would
learn that near gates are soft -- the opposite of the truth.
"""

from __future__ import annotations

import math
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .coco_data import CLIPS, Frame, letterbox_params

DEFAULT_SIZE = (384, 288)


# --------------------------------------------------------------------------- #
# augmentation config
# --------------------------------------------------------------------------- #
class AugCfg:
    """Magnitudes are absolute, not scaled by a global `strength`.

    `max_hue` is in OpenCV hue units, where the full circle is 180, so 5 units
    == 10 real degrees. The brief said "hue only very slightly (within +-5),
    red is the whole point"; 5 is read as OpenCV units to match the convention
    already used in gnet/dataset.py. Pass --max-hue 2.5 for +-5 real degrees.
    """

    def __init__(self, zoom_max: float = 2.0, rotate_deg: float = 15.0,
                 translate: float = 0.10, hflip_p: float = 0.5,
                 brightness: float = 0.30, contrast: float = 0.30,
                 saturation: float = 0.35, max_hue: float = 5.0,
                 blur_p: float = 0.35, blur_k: tuple[int, int] = (5, 15),
                 noise_p: float = 0.35, noise_sigma: float = 12.0,
                 photo_p: float = 0.85):
        self.zoom_max = zoom_max
        self.rotate_deg = rotate_deg
        self.translate = translate
        self.hflip_p = hflip_p
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.max_hue = max_hue
        self.blur_p = blur_p
        self.blur_k = blur_k
        self.noise_p = noise_p
        self.noise_sigma = noise_sigma
        self.photo_p = photo_p

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# --------------------------------------------------------------------------- #
# affine helpers
# --------------------------------------------------------------------------- #
def _h(m: np.ndarray) -> np.ndarray:
    """2x3 -> 3x3."""
    out = np.eye(3, dtype=np.float64)
    out[:2] = m
    return out


def geometric(src_wh: tuple[int, int], dst_wh: tuple[int, int],
              cfg: AugCfg | None, rng: random.Random
              ) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int], float, bool]:
    """Plan the geometry. Returns (M 3x3, crop xywh, resize wh, angle, flip).

    M maps original pixel coords to output pixel coords and is what the mask is
    rasterised through. The caller executes the image side as
    crop -> resize -> rotate, which is the same transform with better filtering.
    """
    W, H = src_wh
    ow, oh = dst_wh
    s0 = min(ow / W, oh / H)                       # plain letterbox scale

    if cfg is None:
        z, ang, flip, tx, ty = 1.0, 0.0, False, 0.0, 0.0
    else:
        z = math.exp(rng.uniform(0.0, math.log(max(1.0, cfg.zoom_max))))
        ang = rng.uniform(-cfg.rotate_deg, cfg.rotate_deg)
        flip = rng.random() < cfg.hflip_p
        tx = rng.uniform(-cfg.translate, cfg.translate)
        ty = rng.uniform(-cfg.translate, cfg.translate)

    s = s0 * z
    r = math.radians(ang)
    k = abs(math.cos(r)) + abs(math.sin(r))        # grow the crop so rotation has pixels
    win_w, win_h = ow * k / s, oh * k / s

    cx = W / 2 + tx * win_w
    cy = H / 2 + ty * win_h
    # keep the window on the image when it fits; otherwise centre it and accept pad
    cx = min(max(cx, win_w / 2), W - win_w / 2) if win_w <= W else W / 2
    cy = min(max(cy, win_h / 2), H - win_h / 2) if win_h <= H else H / 2

    x0, y0 = cx - win_w / 2, cy - win_h / 2
    rw, rh = max(1, int(round(ow * k))), max(1, int(round(oh * k)))

    # crop (float rect -> int rect, the fraction is folded into the scale below)
    ix0, iy0 = int(math.floor(x0)), int(math.floor(y0))
    ix1, iy1 = int(math.ceil(x0 + win_w)), int(math.ceil(y0 + win_h))
    crop = (ix0, iy0, ix1 - ix0, iy1 - iy0)

    T = _h(np.array([[1, 0, -ix0], [0, 1, -iy0]], dtype=np.float64))
    S = _h(np.array([[rw / crop[2], 0, 0], [0, rh / crop[3], 0]], dtype=np.float64))
    R = _h(cv2.getRotationMatrix2D((rw / 2.0, rh / 2.0), ang, 1.0))
    C = _h(np.array([[1, 0, -(rw - ow) / 2.0], [0, 1, -(rh - oh) / 2.0]],
                    dtype=np.float64))
    M = C @ R @ S @ T
    if flip:
        F = _h(np.array([[-1, 0, ow - 1.0], [0, 1, 0]], dtype=np.float64))
        M = F @ M
    return M, crop, (rw, rh), ang, flip


def warp_image(img: np.ndarray, crop, resize_wh, ang, flip,
               dst_wh: tuple[int, int]) -> np.ndarray:
    x, y, w, h = crop
    H, W = img.shape[:2]
    # pad only the part of the window that fell outside the image
    px0, py0 = max(0, -x), max(0, -y)
    sx0, sy0 = max(0, x), max(0, y)
    sx1, sy1 = min(W, x + w), min(H, y + h)
    patch = img[sy0:sy1, sx0:sx1]
    if (patch.shape[1], patch.shape[0]) != (w, h):
        full = np.zeros((h, w) + img.shape[2:], dtype=img.dtype)
        full[py0:py0 + patch.shape[0], px0:px0 + patch.shape[1]] = patch
        patch = full

    rw, rh = resize_wh
    interp = cv2.INTER_AREA if rw < patch.shape[1] else cv2.INTER_LINEAR
    out = cv2.resize(patch, (rw, rh), interpolation=interp)

    ow, oh = dst_wh
    if abs(ang) > 1e-6 or (rw, rh) != (ow, oh):
        R = cv2.getRotationMatrix2D((rw / 2.0, rh / 2.0), ang, 1.0)
        R[0, 2] -= (rw - ow) / 2.0
        R[1, 2] -= (rh - oh) / 2.0
        out = cv2.warpAffine(out, R, (ow, oh), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if flip:
        out = out[:, ::-1].copy()
    return out


def warp_mask(fr: Frame, M: np.ndarray, dst_wh: tuple[int, int],
              supersample: int = 4) -> np.ndarray:
    """Rasterise outer-minus-inner through M. The mask is never resampled."""
    ow, oh = dst_wh
    S = max(1, int(supersample))
    big = np.zeros((oh * S, ow * S), dtype=np.uint8)

    def draw(polys, value):
        pts = []
        for p in polys:
            q = np.concatenate([p, np.ones((len(p), 1))], axis=1) @ M.T
            pts.append(np.round(q[:, :2] * S).astype(np.int32))
        if pts:
            cv2.fillPoly(big, pts, value)

    draw(fr.outer, 1)
    draw(fr.inner, 0)
    if S == 1:
        return big.astype(np.float32)
    soft = cv2.resize(big.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA)
    return (soft >= 0.5).astype(np.float32)


# --------------------------------------------------------------------------- #
# photometric
# --------------------------------------------------------------------------- #
def _motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((size, size), dtype=np.float32)
    k[size // 2, :] = 1.0
    R = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, R, (size, size))
    t = k.sum()
    return k / t if t > 1e-6 else np.ones((1, 1), np.float32)


def photometric(img: np.ndarray, cfg: AugCfg, rng: random.Random) -> np.ndarray:
    if rng.random() < cfg.photo_p:
        a = 1.0 + rng.uniform(-cfg.contrast, cfg.contrast)       # contrast
        b = 255.0 * rng.uniform(-cfg.brightness, cfg.brightness) * 0.5
        img = cv2.convertScaleAbs(img, alpha=a, beta=b)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-cfg.max_hue, cfg.max_hue)) % 180.0
        hsv[..., 1] *= 1.0 + rng.uniform(-cfg.saturation, cfg.saturation)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    if rng.random() < cfg.blur_p:
        lo, hi = cfg.blur_k
        ks = rng.randrange(lo | 1, (hi | 1) + 1, 2)
        img = cv2.filter2D(img, -1, _motion_kernel(ks, rng.uniform(0, 180)))

    if rng.random() < cfg.noise_p:
        sigma = rng.uniform(2.0, cfg.noise_sigma)
        n = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class GateCocoDataset(Dataset):
    """(image 3xHxW float RGB in [0,1], mask 1xHxW float, meta)."""

    def __init__(self, image_dir: str, frames: list[Frame],
                 size: tuple[int, int] = DEFAULT_SIZE,
                 aug: AugCfg | None = None, seed: int = 0,
                 supersample: int = 4, png_root: str | None = None):
        self.image_dir = image_dir
        self.frames = frames
        self.size = size
        self.aug = aug
        self.seed = seed
        self.supersample = supersample
        self.png_root = png_root
        self.epoch = 0
        self.paths = [self._resolve(f) for f in frames]
        self.n_png = sum(1 for p in self.paths if p.endswith(".png"))

    def _resolve(self, fr: Frame) -> str:
        """Prefer the lossless original over the JPEG Roboflow re-encoded.

        Only safe because the export applied auto-orient and nothing else: the
        PNGs are the same 1640x1232 pixels, so the polygon coordinates are
        valid against either file. Verified before switching -- mean |diff|
        1.2-1.8 of 255, i.e. JPEG quantisation only, no rotation or rescale.
        Falls back to the JPEG silently per file so one missing PNG cannot
        stop a run; `n_png` reports how many actually resolved.
        """
        if self.png_root:
            p = os.path.join(self.png_root, fr.clip, fr.orig)
            if os.path.exists(p):
                return p
        return os.path.join(self.image_dir, fr.file_name)

    def __len__(self) -> int:
        return len(self.frames)

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def __getitem__(self, idx: int):
        fr = self.frames[idx]
        img = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.paths[idx])
        if (img.shape[1], img.shape[0]) != (fr.width, fr.height):
            raise ValueError(f"{self.paths[idx]}: {img.shape[1]}x{img.shape[0]} "
                             f"but the annotation says {fr.width}x{fr.height}")
        rng = random.Random((self.seed * 1000003) ^ (self.epoch * 7919) ^ (idx * 104729))

        M, crop, rwh, ang, flip = geometric((fr.width, fr.height), self.size,
                                            self.aug, rng)
        out = warp_image(img, crop, rwh, ang, flip, self.size)
        mask = warp_mask(fr, M, self.size, self.supersample)
        if self.aug is not None:
            out = photometric(out, self.aug, rng)

        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(mask))[None]
        return x, y, {"name": fr.orig, "clip": fr.clip, "index": idx,
                      "is_null": bool(fr.is_null)}


def collate(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([b[1] for b in batch]),
            [b[2] for b in batch])


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
class ClipBalancedSampler(Sampler[int]):
    """Flattens the clip imbalance and pins the share of null frames.

    track is 66% of the labelled train frames (216 of 327) and would otherwise
    dominate; bg is 100% null and would otherwise never appear next to a gate.
    Each draw first decides null vs labelled (`null_frac`), then picks a clip
    uniformly among the clips that HAVE that kind of frame, then a frame
    uniformly inside the clip. Sampling is with replacement, so a small clip is
    simply seen more often -- blur has 17 labelled frames and gets drawn ~95
    times an epoch, which only works because the augmentation is strong.

    `power` interpolates: 1.0 = flat across clips (the brief), 0.0 = natural
    frequency, 0.5 = sqrt-frequency, the usual compromise.
    """

    def __init__(self, frames: list[Frame], null_frac: float = 0.15,
                 epoch_size: int | None = None, power: float = 1.0, seed: int = 0):
        self.null_frac = float(null_frac)
        self.epoch_size = int(epoch_size or len(frames))
        self.seed = seed
        self.epoch = 0
        self.pools: dict[bool, dict[str, list[int]]] = {False: {}, True: {}}
        for i, fr in enumerate(frames):
            self.pools[bool(fr.is_null)].setdefault(fr.clip, []).append(i)
        self.weights: dict[bool, tuple[list[str], list[float]]] = {}
        for is_null, by_clip in self.pools.items():
            clips = sorted(by_clip)
            w = [len(by_clip[c]) ** (1.0 - power) for c in clips]
            tot = sum(w) or 1.0
            self.weights[is_null] = (clips, [x / tot for x in w])

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def stats(self) -> dict:
        out = {}
        for is_null, (clips, w) in self.weights.items():
            kind = "null" if is_null else "labelled"
            share = (self.null_frac if is_null else 1.0 - self.null_frac)
            out[kind] = {c: {"frames": len(self.pools[is_null][c]),
                             "draws_per_epoch": round(self.epoch_size * share * wi, 1),
                             "repeats": round(self.epoch_size * share * wi
                                              / max(1, len(self.pools[is_null][c])), 2)}
                         for c, wi in zip(clips, w)}
        return out

    def __len__(self) -> int:
        return self.epoch_size

    def __iter__(self):
        rng = random.Random((self.seed * 7919) ^ (self.epoch * 104729))
        for _ in range(self.epoch_size):
            is_null = rng.random() < self.null_frac
            if not self.pools[is_null]:
                is_null = not is_null
            clips, w = self.weights[is_null]
            clip = rng.choices(clips, weights=w, k=1)[0]
            yield rng.choice(self.pools[is_null][clip])


__all__ = ["AugCfg", "ClipBalancedSampler", "DEFAULT_SIZE", "GateCocoDataset",
           "collate", "geometric", "photometric", "warp_image", "warp_mask"]
