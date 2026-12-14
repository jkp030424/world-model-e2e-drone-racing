"""Paper figure: GateNet (adopted ep47, gatenet_240x320.onnx) on one photo, at the photo's own resolution.

The network only runs at 320x240. For the figure the logit map is upsampled
(bilinear) to the photo resolution and thresholded at 0 (= sigmoid 0.5), so the
mask edge is smooth at full size. No detail is invented: the mask is the same
decision as the 320x240 output, just drawn at higher resolution.

    ~/miniconda3/envs/gatenet/bin/python figures_paper/make_fig.py
"""
import os

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "..", "handoff_ros", "gatenet_ros", "configs", "gatenet_240x320.onnx")
BORDER = 12          # grey picture frame around the supplied image
DPI = 300

img = cv2.imread(os.path.join(HERE, "input.webp"))
img = img[BORDER:-BORDER, BORDER:-BORDER]
H, W = img.shape[:2]

small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
logit = sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(240, 320)

mask320 = (logit >= 0).astype(np.uint8)
mask_full = (cv2.resize(logit, (W, H), interpolation=cv2.INTER_LINEAR) >= 0).astype(np.uint8)
prob_full = 1 / (1 + np.exp(-cv2.resize(logit, (W, H), interpolation=cv2.INTER_LINEAR)))

# overlay: mask in green, outline in white
ov = img.copy()
green = np.zeros_like(img); green[:] = (60, 200, 60)
ov[mask_full > 0] = (0.45 * img[mask_full > 0] + 0.55 * green[mask_full > 0]).astype(np.uint8)
cnts, _ = cv2.findContours(mask_full, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(ov, cnts, -1, (255, 255, 255), max(2, W // 400), cv2.LINE_AA)


def save(name, bgr_or_gray):
    a = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2RGB)
    Image.fromarray(a).save(os.path.join(HERE, name), dpi=(DPI, DPI))


save("fig_input.png", img)
save("fig_mask.png", mask_full * 255)
save("fig_overlay.png", ov)
# side by side: input | mask | overlay, with a white gap
gap = np.full((H, W // 40, 3), 255, np.uint8)
m3 = cv2.cvtColor(mask_full * 255, cv2.COLOR_GRAY2BGR)
save("fig_triptych.png", np.hstack([img, gap, m3, gap, ov]))
# raw 320x240 output, nearest-upscaled (shows the true network resolution)
save("fig_mask_320_nearest.png", cv2.resize(mask320 * 255, (W, H), interpolation=cv2.INTER_NEAREST))

print(f"photo {W}x{H}, gate px (320x240) {mask320.sum()} / {mask320.size}, "
      f"prob max {prob_full.max():.3f}")
for f in sorted(os.listdir(HERE)):
    if f.startswith("fig_"):
        im = Image.open(os.path.join(HERE, f)); print(f, im.size, im.info.get("dpi"))
