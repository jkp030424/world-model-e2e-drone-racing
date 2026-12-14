"""Dataset over data/u320_v1 (built by scripts/build_u320.py).

train: augmentation reads the 2x undistorted pair (640x480, K x2) so that the
       zoom (up to 2x) crops real pixels, then lands on 320x240 through the SAME
       geometric()/warp_image()/photometric() as gnet/real_dataset.py.
       The mask goes through the identical crop/resize/rotate as a float and is
       thresholded once at 0.5 (one effective resample, no rim thinning).
valid: the 1x pair = exact flight path (INTER_AREA 320x240 -> remap). No aug.
"""

from __future__ import annotations

import csv
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .real_dataset import AugCfg, geometric, photometric, warp_image

SIZE = (320, 240)


class Rec:
    __slots__ = ("name", "stem", "clip", "split", "is_null", "n_outer", "area_1x")

    def __init__(self, row: dict):
        self.name = row["name"]
        self.stem = row["stem"]
        self.clip = row["clip"]
        self.split = row["split"]
        self.is_null = bool(int(row["is_null"]))
        self.n_outer = int(row["n_outer"])
        self.area_1x = int(row["area_1x"])


def load_index(root: str, split: str) -> list[Rec]:
    with open(os.path.join(root, "index.csv")) as f:
        return [Rec(r) for r in csv.DictReader(f) if r["split"] == split]


class U320Dataset(Dataset):
    def __init__(self, root: str, recs: list[Rec], aug: AugCfg | None,
                 seed: int = 0, use_2x: bool = True):
        self.root, self.recs, self.aug, self.seed = root, recs, aug, seed
        self.use_2x = use_2x and aug is not None
        self.epoch = 0

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def __len__(self) -> int:
        return len(self.recs)

    def _read(self, r: Rec, scale: str):
        d = os.path.join(self.root, r.split)
        img = cv2.imread(os.path.join(d, f"img{scale}", r.stem + ".png"), cv2.IMREAD_COLOR)
        m = cv2.imread(os.path.join(d, f"mask{scale}", r.stem + ".png"), cv2.IMREAD_GRAYSCALE)
        if img is None or m is None:
            raise FileNotFoundError(f"{d}/{scale}/{r.stem}")
        return img, (m > 127).astype(np.float32)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        if self.aug is None:
            img, m = self._read(r, "1x")
            out, mask = img, m
        else:
            img, m = self._read(r, "2x" if self.use_2x else "1x")
            rng = random.Random((self.seed * 1000003) ^ (self.epoch * 7919) ^ (idx * 104729))
            H, W = img.shape[:2]
            _, crop, rwh, ang, flip = geometric((W, H), SIZE, self.aug, rng)
            out = warp_image(img, crop, rwh, ang, flip, SIZE)
            mask = (warp_image(m, crop, rwh, ang, flip, SIZE) >= 0.5).astype(np.float32)
            out = photometric(out, self.aug, rng)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(mask))[None]
        return x, y, {"name": r.name, "clip": r.clip, "index": idx,
                      "is_null": bool(r.is_null)}


__all__ = ["Rec", "U320Dataset", "load_index", "SIZE"]
