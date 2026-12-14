#!/usr/bin/env python
"""Export G (models_v3) to G_flax.npz + test_vectors.npz, check numpy == torch.

    python scripts_v3/export_v3.py --ckpt runs_v3/main/last.pt --out out/v3/handoff_v3

G_flax.npz      G/<param>: conv kernels HWIO, InstanceNorm affine as-is; _meta JSON
test_vectors.npz mask_in (16,64,64) {0,1}, noise (16,64,64) U[-1,1],
                out_tanh (16,64,64), out_binary (16,64,64) -- torch CPU float32
check.json      numpy reference vs torch CPU: max |tanh diff|, flipped pixels
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts_v3"))
import reference_forward as RF               # noqa: E402
from stochgan import models_v3 as M          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sim", default="out/v3/train_set/sim_masks.npz")
    ap.add_argument("--eval", default="out/v3/eval/eval.json")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    G = M.NoisyGenerator()
    G.load_state_dict(ck["G"])
    G.eval()
    blob = {}
    for k, v in G.state_dict().items():
        x = v.numpy()
        blob[f"G/{k}"] = x.transpose(2, 3, 1, 0) if x.ndim == 4 else x
    meta = {"version": "v3", "epoch": int(ck.get("epoch", -1)),
            "arch": "SkyDreamer App.B: c7s1-32,d64,d128,6xR128,u64,u32,c7s1-1-tanh",
            "conv_layout": "HWIO", "norm": "InstanceNorm affine == GroupNorm(groups=C), biased var, eps 1e-5",
            "padding": "reflect k//2 for c7s1, R, u; ZERO pad 1 for d64/d128 (stride 2)",
            "upsample": "nearest x2 + 3x3 conv (no ConvTranspose)",
            "input": "concat([2*mask-1, U(-1,1) noise]) -> 2 ch, 64x64 stretched 4:3 (fx 52.015, fy 69.254)",
            "output": "tanh; binarise (y+1)/2 > 0.5",
            "insertion_point": "render -> THIS -> rolling shutter -> erosion -> policy",
            "trained_on": {"sim": "boseong render v1 (commit e55da7b), tilt 25-35",
                           "real": "hand-held videos, GateNet v2 flight path (gatenet_K 260.076/259.704/159.5/119.5)",
                           "train_set": ck.get("args", {}).get("sim")},
            "n_blocks": 6, "ngf": 32}
    if os.path.exists(a.eval):
        meta["eval"] = {k: v for k, v in json.load(open(a.eval)).items()
                        if k in ("baseline", "G", "noGAN", "distance", "adopt_G")}
        meta["eval"]["G"].pop("fake_detail", None)
    blob["_meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    wpath = os.path.join(a.out, "G_flax.npz")
    np.savez(wpath, **blob)

    z = np.load(wpath, allow_pickle=False)
    bad = [k for k, v in G.state_dict().items()
           if not np.array_equal(z[f"G/{k}"].transpose(3, 2, 0, 1) if z[f"G/{k}"].ndim == 4
                                 else z[f"G/{k}"], v.numpy())]
    masks = (np.load(a.sim)["masks"] > 0).astype(np.uint8)
    area = masks.reshape(len(masks), -1).sum(1)
    order = np.argsort(area)
    pick = order[np.linspace(0, len(order) - 1, a.n).round().astype(int)]
    mask_in = masks[pick]
    noise = RF.sample_noise(np.random.default_rng(a.seed), mask_in.shape)
    with torch.no_grad():
        y_t = G(M.to_pm1(torch.from_numpy(mask_in.astype(np.float32))[:, None]),
                torch.from_numpy(noise)[:, None])[:, 0].numpy()
    y_n = RF.Generator(wpath)(RF.make_input(mask_in, noise))[..., 0]
    bt, bn = RF.binarize(y_t), RF.binarize(y_n)
    np.savez(os.path.join(a.out, "test_vectors.npz"), mask_in=mask_in, noise=noise,
             out_tanh=y_t.astype(np.float32), out_binary=bt,
             _meta=np.array(json.dumps({"seed": a.seed, "source": "torch CPU float32",
                                        "ckpt_epoch": meta["epoch"]})))
    chk = {"roundtrip_mismatch": bad, "max_abs_tanh_diff_numpy_vs_torch": float(np.abs(y_t - y_n).max()),
           "flipped_pixels": int((bt != bn).sum()), "total_pixels": int(bt.size),
           "n_vectors": int(a.n), "gate_px_range": [int(area[pick].min()), int(area[pick].max())]}
    json.dump(chk, open(os.path.join(a.out, "check.json"), "w"), indent=1)
    print(json.dumps(chk, indent=1))
    if bad or chk["flipped_pixels"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
