"""Dataset, clip-level splitting and augmentation for gate-border segmentation."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .cvat_io import ImageAnnotation, corners_from_annotation, parse_cvat_xml, rasterise_mask


# --------------------------------------------------------------------------- #
# clip bookkeeping
# --------------------------------------------------------------------------- #
def clip_id_from_name(name: str, manifest: dict[str, str] | None = None) -> str:
    """Clip identity for a frame file name.

    Prefers the manifest (written by extract_frames.py / make_synthetic.py).
    Falls back to the file-name prefix before the last '_', which matches the
    `<clip>_<frame>.png` convention both generators use.
    """
    base = os.path.basename(name)
    if manifest and base in manifest:
        return manifest[base]
    stem = os.path.splitext(base)[0]
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def load_manifest(path: str | None) -> dict[str, str]:
    """frame file name -> clip_id, from a manifest.csv with those column names."""
    if not path or not os.path.exists(path):
        return {}
    import csv
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if "filename" in row and "clip_id" in row:
                out[os.path.basename(row["filename"])] = row["clip_id"]
    return out


def split_by_clip(anns: list[ImageAnnotation], manifest: dict[str, str],
                  val_fraction: float = 0.25, seed: int = 0
                  ) -> tuple[list[ImageAnnotation], list[ImageAnnotation]]:
    """Split frames so that no clip contributes to both sides."""
    clips = sorted({clip_id_from_name(a.name, manifest) for a in anns})
    rng = random.Random(seed)
    rng.shuffle(clips)
    n_val = max(1, int(round(len(clips) * val_fraction))) if len(clips) > 1 else 0
    val_clips = set(clips[:n_val])
    train = [a for a in anns if clip_id_from_name(a.name, manifest) not in val_clips]
    val = [a for a in anns if clip_id_from_name(a.name, manifest) in val_clips]
    return train, val


# --------------------------------------------------------------------------- #
# augmentation
# --------------------------------------------------------------------------- #
@dataclass
class AugmentConfig:
    """`strength` scales every magnitude; 0 disables augmentation entirely."""
    strength: float = 1.0
    affine_prob: float = 0.8
    max_rotate_deg: float = 12.0
    max_translate_frac: float = 0.08
    scale_range: tuple[float, float] = (0.85, 1.20)
    max_shear_deg: float = 5.0
    hflip_prob: float = 0.0       # off by default: gate_id matching is handedness-sensitive
    hsv_prob: float = 0.8
    max_hue_shift: float = 10.0   # degrees on the OpenCV 0-179 hue scale
    max_sat_scale: float = 0.35
    max_val_scale: float = 0.35
    blur_prob: float = 0.3
    max_blur_kernel: int = 11
    noise_prob: float = 0.4
    max_noise_sigma: float = 14.0  # in 0-255 units

    def scaled(self) -> "AugmentConfig":
        s = max(0.0, float(self.strength))
        return AugmentConfig(
            strength=s,
            affine_prob=self.affine_prob * min(1.0, s),
            max_rotate_deg=self.max_rotate_deg * s,
            max_translate_frac=self.max_translate_frac * s,
            scale_range=(1.0 + (self.scale_range[0] - 1.0) * s,
                         1.0 + (self.scale_range[1] - 1.0) * s),
            max_shear_deg=self.max_shear_deg * s,
            hflip_prob=self.hflip_prob,
            hsv_prob=self.hsv_prob * min(1.0, s),
            max_hue_shift=self.max_hue_shift * s,
            max_sat_scale=self.max_sat_scale * s,
            max_val_scale=self.max_val_scale * s,
            blur_prob=self.blur_prob * min(1.0, s),
            max_blur_kernel=max(3, int(self.max_blur_kernel * min(1.0, s)) | 1),
            noise_prob=self.noise_prob * min(1.0, s),
            max_noise_sigma=self.max_noise_sigma * s,
        )


def _motion_blur_kernel(size: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((size, size), dtype=np.float32)
    k[size // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (size, size))
    s = k.sum()
    return k / s if s > 1e-6 else np.ones((1, 1), dtype=np.float32)


def augment(img: np.ndarray, mask: np.ndarray, cfg: AugmentConfig,
            rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """img uint8 HxWx3 BGR, mask float32 HxW in [0,1]. Geometry is applied to both."""
    if cfg.strength <= 0:
        return img, mask
    c = cfg.scaled()
    h, w = img.shape[:2]

    if rng.random() < c.affine_prob:
        ang = rng.uniform(-c.max_rotate_deg, c.max_rotate_deg)
        sc = rng.uniform(*c.scale_range)
        tx = rng.uniform(-c.max_translate_frac, c.max_translate_frac) * w
        ty = rng.uniform(-c.max_translate_frac, c.max_translate_frac) * h
        shear = np.tan(np.radians(rng.uniform(-c.max_shear_deg, c.max_shear_deg)))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M[0, 1] += shear
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    if c.hflip_prob > 0 and rng.random() < c.hflip_prob:
        img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()

    if rng.random() < c.hsv_prob:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-c.max_hue_shift, c.max_hue_shift)) % 180.0
        hsv[..., 1] *= 1.0 + rng.uniform(-c.max_sat_scale, c.max_sat_scale)
        hsv[..., 2] *= 1.0 + rng.uniform(-c.max_val_scale, c.max_val_scale)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    if rng.random() < c.blur_prob:
        ksize = rng.choice([k for k in range(3, c.max_blur_kernel + 1, 2)]) \
            if c.max_blur_kernel >= 3 else 3
        img = cv2.filter2D(img, -1, _motion_blur_kernel(ksize, rng.uniform(0, 180)))

    if rng.random() < c.noise_prob:
        sigma = rng.uniform(0, c.max_noise_sigma)
        noisy = img.astype(np.float32) + np.random.normal(0, sigma, img.shape)
        img = np.clip(noisy, 0, 255).astype(np.uint8)

    return img, np.clip(mask, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class GateMaskDataset(Dataset):
    """Yields (image CHW float32 in [0,1] RGB, mask 1HW float32, meta dict)."""

    def __init__(self, image_dir: str, anns: list[ImageAnnotation],
                 size: tuple[int, int] = (360, 240),
                 augment_cfg: AugmentConfig | None = None,
                 manifest: dict[str, str] | None = None,
                 supersample: int = 2, seed: int = 0):
        self.image_dir = image_dir
        self.anns = anns
        self.size = size  # (width, height)
        self.aug = augment_cfg
        self.manifest = manifest or {}
        self.supersample = supersample
        self.seed = seed

    def __len__(self) -> int:
        return len(self.anns)

    def __getitem__(self, idx: int):
        ann = self.anns[idx]
        path = os.path.join(self.image_dir, ann.name)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        w, h = self.size
        if (img.shape[1], img.shape[0]) != (w, h):
            interp = cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_LINEAR
            img = cv2.resize(img, (w, h), interpolation=interp)
        mask = rasterise_mask(ann, out_size=(w, h), supersample=self.supersample)

        if self.aug is not None:
            rng = random.Random((self.seed * 1000003) ^ (idx * 7919))
            img, mask = augment(img, mask, self.aug, rng)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(mask))[None]
        meta = {"name": ann.name,
                "clip_id": clip_id_from_name(ann.name, self.manifest),
                "index": idx}
        return x, y, meta


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    metas = [b[2] for b in batch]
    return xs, ys, metas


def load_annotations(xml_path: str) -> list[ImageAnnotation]:
    return parse_cvat_xml(xml_path)


def load_poses(path: str | None) -> dict:
    """Ground-truth poses written by make_synthetic.py (absent for real data)."""
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


__all__ = ["GateMaskDataset", "AugmentConfig", "augment", "collate", "split_by_clip",
           "load_annotations", "load_manifest", "load_poses", "clip_id_from_name",
           "corners_from_annotation"]
