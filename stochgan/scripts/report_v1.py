"""Presentation figures for v1 -> out/report_v1/.

  reproj_v0_vs_v1.jpg     same real frame: original | v0 reproj | v1 reproj
                          (written by report_v1_data.py; the 2.43x scale error)
  grid_sim_gen_real.png   sim | G output | real, 16 each
  noise_grid.png          4 sim inputs x 4 noise draws
  loss_curves.png         training losses
  summary_table.png       the numbers that matter, one image
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import models                      # noqa: E402
from scripts.eval_v0 import load_G, translate, panel   # noqa: E402


def triptych(sim, gen, real, out_path, k=16, cols=4, scale=4, seed=0):
    rng = np.random.default_rng(seed)
    si = rng.choice(len(sim), k, replace=False)
    ri = rng.choice(len(real), k, replace=False)
    sheet = np.concatenate([panel(sim, si, cols, scale, "sim (G input)"),
                            panel(gen, si, cols, scale, "G output"),
                            panel(real, ri, cols, scale, "real")], 1)
    cv2.imwrite(out_path, sheet)
    print(f"  {out_path}")


@torch.no_grad()
def noise_grid(G, sim, out_path, device, n=4, draws=4, scale=5, seed=11):
    """One row per input: the input, then `draws` outputs from different noise."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(sim), n, replace=False)
    g = torch.Generator(device=device).manual_seed(seed)
    x = models.to_pm1(torch.from_numpy(sim[pick].astype(np.float32))
                      .unsqueeze(1).to(device))
    outs = [models.binarize(G(x, G.sample_noise(x, generator=g)))[:, 0].cpu().numpy()
            for _ in range(draws)]

    def cell(m, label, tint=None):
        img = (m.astype(np.uint8) * 255)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if tint is not None:
            img[m > 0] = tint
        img = cv2.resize(img, (m.shape[1] * scale, m.shape[0] * scale),
                         interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 220, 220), 1, cv2.LINE_AA)
        return cv2.copyMakeBorder(img, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(70, 70, 70))

    rows = []
    for r, i in enumerate(pick):
        cells = [cell(sim[i] > 0, "input", (90, 200, 90))]
        cells += [cell(outs[d][r], f"z{d + 1}") for d in range(draws)]
        rows.append(np.concatenate(cells, 1))
    cv2.imwrite(out_path, np.concatenate(rows, 0))
    print(f"  {out_path}")


def loss_curves(hist_path, out_path, w=1100, h=420):
    h_ = json.load(open(hist_path))
    ep = np.array([r["epoch"] for r in h_], float)
    series = [("g_adv", (90, 180, 255)), ("cycle", (120, 230, 120)),
              ("d_a", (255, 160, 90)), ("d_b", (200, 120, 255))]
    img = np.full((h, w, 3), 22, np.uint8)
    pad_l, pad_b, pad_t, pad_r = 60, 44, 34, 150
    pw, ph = w - pad_l - pad_r, h - pad_b - pad_t
    # log y: g_adv sits near 2 while the discriminator losses fall below 1e-3,
    # and on a linear axis the collapse that matters is an invisible flat line
    allv = np.concatenate([[max(r[k], 1e-6) for r in h_] for k, _ in series])
    lo, hi = np.log10(allv.min() * 0.7), np.log10(allv.max() * 1.4)
    ypos = lambda v: pad_t + ph * (1 - (np.log10(np.maximum(v, 1e-6)) - lo) / (hi - lo))
    for d in range(int(np.floor(lo)), int(np.ceil(hi)) + 1):
        for m in (1, 2, 5):
            val = m * 10.0 ** d
            if not lo <= np.log10(val) <= hi:
                continue
            y = int(ypos(val))
            cv2.line(img, (pad_l, y), (pad_l + pw, y),
                     (48, 48, 48) if m == 1 else (34, 34, 34), 1)
            cv2.putText(img, f"{val:g}", (6, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (150, 150, 150), 1, cv2.LINE_AA)
    for k, col in series:
        v = np.array([r[k] for r in h_], float)
        pts = np.stack([pad_l + pw * ep / max(ep.max(), 1), ypos(v)], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
    for i, (k, col) in enumerate(series):
        y = pad_t + 18 + i * 22
        cv2.line(img, (pad_l + pw + 16, y), (pad_l + pw + 44, y), col, 3)
        cv2.putText(img, k, (pad_l + pw + 52, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (225, 225, 225), 1, cv2.LINE_AA)
    decay = next((r["epoch"] for r in h_ if r["lr"] < h_[0]["lr"]), None)
    if decay is not None:
        x = int(pad_l + pw * decay / max(ep.max(), 1))
        cv2.line(img, (x, pad_t), (x, pad_t + ph), (110, 110, 110), 1, cv2.LINE_AA)
        cv2.putText(img, "lr decay", (x + 5, pad_t + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(img, "StochGAN v1 training losses", (pad_l, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(img, "epoch", (pad_l + pw // 2 - 20, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)
    print(f"  {out_path}")


def summary_table(rows, out_path, title, col_w=(300, 150, 150, 150), rh=34):
    w = sum(col_w)
    img = np.full((rh * (len(rows) + 2) + 16, w, 3), 24, np.uint8)
    cv2.putText(img, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (240, 240, 240), 1, cv2.LINE_AA)
    for r, row in enumerate(rows):
        y = rh * (r + 1) + 24
        if r == 0:
            cv2.line(img, (0, y - rh + 10), (w, y - rh + 10), (70, 70, 70), 1)
        x = 0
        for c, cell in enumerate(row):
            col = (235, 235, 235) if r == 0 or c == 0 else (190, 220, 190)
            cv2.putText(img, str(cell), (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, col, 1, cv2.LINE_AA)
            x += col_w[c]
        if r == 0:
            cv2.line(img, (0, y + 10), (w, y + 10), (70, 70, 70), 1)
    cv2.imwrite(out_path, img)
    print(f"  {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v1/last.pt")
    ap.add_argument("--hist", default="runs/v1/history.json")
    ap.add_argument("--sim", default="out/sim_v1_t40/sim_masks.npz")
    ap.add_argument("--real", default="out/real_v1/real_masks.npz")
    ap.add_argument("--eval-v1", default="out/eval_v1/eval.json")
    ap.add_argument("--eval-v0", default="out/eval_v0/eval.json")
    ap.add_argument("--gen", default="out/eval_v1/gen_masks.npz")
    ap.add_argument("--out", default="out/report_v1")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sim = np.load(a.sim)["masks"]
    real = np.load(a.real)["masks"]
    G = load_G(a.ckpt, a.device)
    gen = np.load(a.gen)["masks"] if os.path.exists(a.gen) \
        else translate(G, sim, a.device)

    print("figures:")
    triptych(sim, gen, real, os.path.join(a.out, "grid_sim_gen_real.png"))
    noise_grid(G, sim, os.path.join(a.out, "noise_grid.png"), a.device)
    loss_curves(a.hist, os.path.join(a.out, "loss_curves.png"))

    e1 = json.load(open(a.eval_v1))
    e0 = json.load(open(a.eval_v0)) if os.path.exists(a.eval_v0) else None
    st1, st0 = e1["stats"], (e0 or {}).get("stats")
    g = lambda e, k: e["geometry_iou"][k]
    rows = [["metric", "v0", "v1", "real target"]]
    rows.append(["geometry IoU (strict)", f"{g(e0,'mean'):.3f}" if e0 else "-",
                 f"{g(e1,'mean'):.3f}", "1.000"])
    rows.append(["geometry IoU (1px slack)",
                 f"{e0['geometry_tol1']['iou_dilated']:.3f}" if e0 and 'geometry_tol1' in e0 else "-",
                 f"{e1['geometry_tol1']['iou_dilated']:.3f}", "1.000"])
    rows.append(["noise diversity (fg)",
                 f"{e0['diversity']['fg_disagree']:.3f}" if e0 else "-",
                 f"{e1['diversity']['fg_disagree']:.3f}", "-"])
    for key, nm in (("pixel_ratio", "pixel ratio"), ("thickness", "thickness (px)"),
                    ("thickness_ratio", "thickness / extent")):
        rows.append([f"{nm}: G output",
                     f"{st0['gen'][key]['mean']:.3f}" if st0 else "-",
                     f"{st1['gen'][key]['mean']:.3f}",
                     f"{st1['real'][key]['mean']:.3f}"])
    rows.append(["blob survival >=50% cover",
                 f"{e0['survival']['kept_overall']:.1%}" if e0 else "-",
                 f"{e1['survival']['kept_overall']:.1%}", "-"])
    summary_table(rows, os.path.join(a.out, "summary_table.png"),
                  "StochGAN v1 vs v0  (sim tilt 35-45 deg, camera from calibration)")


if __name__ == "__main__":
    main()
