"""Overlay rendering for qualitative checks."""

from __future__ import annotations

import cv2
import numpy as np

PRED_COLOUR = (0, 0, 255)      # BGR red  : predicted border
GT_COLOUR = (0, 255, 0)        # BGR green: GT border outline
CORNER_COLOUR = (0, 255, 255)  # BGR yellow


def overlay(image_bgr: np.ndarray, pred: np.ndarray | None = None,
            gt: np.ndarray | None = None, threshold: float = 0.5,
            alpha: float = 0.45, detections=None) -> np.ndarray:
    """Original image + translucent predicted mask + GT outline + corner markers."""
    h, w = image_bgr.shape[:2]
    out = image_bgr.copy()

    if pred is not None:
        p = cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        m = (p > threshold)
        tint = np.zeros_like(out)
        tint[m] = PRED_COLOUR
        out = cv2.addWeighted(out, 1.0, tint, alpha, 0)

    if gt is not None:
        g = cv2.resize(gt.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        gb = (g > threshold).astype(np.uint8)
        found = cv2.findContours(gb, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, found[-2], -1, GT_COLOUR, 1)

    if detections:
        for d in detections:
            if d.corners is None:
                continue
            sx, sy = w / (pred.shape[1] if pred is not None else w), \
                     h / (pred.shape[0] if pred is not None else h)
            q = (d.corners * np.array([sx, sy])).astype(int)
            cv2.polylines(out, [q.reshape(-1, 1, 2)], True, CORNER_COLOUR, 1)
            for i, (x, y) in enumerate(q):
                cv2.circle(out, (int(x), int(y)), 3, CORNER_COLOUR, -1)
                cv2.putText(out, str(i), (int(x) + 4, int(y) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, CORNER_COLOUR, 1)
            if d.gate_id is not None:
                cv2.putText(out, f"G{d.gate_id}", tuple(q.mean(axis=0).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, CORNER_COLOUR, 2)
    return out


def grid(images: list[np.ndarray], cols: int = 3, pad: int = 4) -> np.ndarray:
    if not images:
        return np.zeros((1, 1, 3), np.uint8)
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    canvas = np.full((rows * (h + pad) - pad, cols * (w + pad) - pad, 3), 32, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h))
        canvas[r * (h + pad):r * (h + pad) + h, c * (w + pad):c * (w + pad) + w] = im
    return canvas
