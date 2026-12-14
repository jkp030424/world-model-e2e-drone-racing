#!/usr/bin/env python
"""Export v4 G -> G_flax.npz + test_vectors.npz; check numpy reference (and jax.lax,
the ops flax.linen.Conv / ConvTranspose / GroupNorm call) against torch CPU.

    python v4/scripts/export_v4.py --ckpt v4/runs/main/last.pt --out handoff_v4

G_flax.npz keys   <layer>/kernel (HWIO), <layer>/bias; _meta JSON
  layers: c7s1_32, d64, d128, R0..R5/conv1, R0..R5/conv2, u64, u32, c7s1_1
  u64/u32 kernels are already converted for nn.ConvTranspose(padding=((1,2),(1,2)),
  transpose_kernel=False): torch (in,out,kh,kw) -> flip(kh,kw) -> (kh,kw,in,out)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
sys.path.insert(0, V4)
sys.path.insert(0, HERE)
import models_v4 as M                 # noqa: E402
import reference_forward as RF        # noqa: E402

# Sequential index in NoisyGenerator.net.model -> export name
NAMES = {1: "c7s1_32", 4: "d64", 7: "d128", 16: "u64", 19: "u32", 23: "c7s1_1"}
for i in range(6):
    NAMES[(10 + i, 1)] = f"R{i}/conv1"
    NAMES[(10 + i, 5)] = f"R{i}/conv2"


def export_params(G):
    out, src = {}, {}
    for k, v in G.state_dict().items():
        parts = k.split(".")                      # net.model.<i>[.block.<j>].weight|bias
        i = int(parts[2])
        name = NAMES[(i, int(parts[4]))] if parts[3] == "block" else NAMES[i]
        x = v.numpy()
        if parts[-1] == "weight":
            if name in ("u64", "u32"):            # ConvTranspose2d (in,out,kh,kw)
                x = x[:, :, ::-1, ::-1].transpose(2, 3, 0, 1)
            else:                                 # Conv2d (out,in,kh,kw)
                x = x.transpose(2, 3, 1, 0)
            out[f"{name}/kernel"] = np.ascontiguousarray(x, np.float32)
        else:
            out[f"{name}/bias"] = x.astype(np.float32)
        src[f"{name}/{'kernel' if parts[-1] == 'weight' else 'bias'}"] = k
    return out, src


def jax_forward(p, x):
    """Same graph with jax.lax -- what flax.linen layers call underneath."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    dn = ("NHWC", "HWIO", "NHWC")

    def conv(h, name, stride=1):
        return lax.conv_general_dilated(h, p[f"{name}/kernel"], (stride, stride), "VALID",
                                        dimension_numbers=dn) + p[f"{name}/bias"]

    def ct(h, name):                              # == flax nn.ConvTranspose(padding=((1,2),(1,2)))
        return lax.conv_transpose(h, p[f"{name}/kernel"], (2, 2), ((1, 2), (1, 2)),
                                  dimension_numbers=dn) + p[f"{name}/bias"]

    def inorm(h):
        mu = h.mean((1, 2), keepdims=True)
        return (h - mu) / jnp.sqrt(((h - mu) ** 2).mean((1, 2), keepdims=True) + 1e-5)

    rp = lambda h, n: jnp.pad(h, ((0, 0), (n, n), (n, n), (0, 0)), mode="reflect")
    zp = lambda h: jnp.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)))
    r = jax.nn.relu
    with jax.default_device(jax.devices("cpu")[0]):
        h = r(inorm(conv(rp(x, 3), "c7s1_32")))
        h = r(inorm(conv(zp(h), "d64", 2)))
        h = r(inorm(conv(zp(h), "d128", 2)))
        for i in range(6):
            t = r(inorm(conv(rp(h, 1), f"R{i}/conv1")))
            h = h + inorm(conv(rp(t, 1), f"R{i}/conv2"))
        h = r(inorm(ct(h, "u64")))
        h = r(inorm(ct(h, "u32")))
        return np.asarray(jnp.tanh(conv(rp(h, 3), "c7s1_1")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sim", default=os.path.join(V4, "data_matched", "sim_masks.npz"))
    ap.add_argument("--eval", default="")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    G = M.NoisyGenerator()
    G.load_state_dict(ck["G"])
    G.eval()
    blob, src = export_params(G)
    meta = {"version": "v4", "epoch": int(ck.get("epoch", -1)) + 1,
            "arch": "SkyDreamer App.B: c7s1-32, d64, d128, 6xR128, u64, u32, c7s1-1-tanh",
            "input": "(N,64,64,2) NHWC: ch0 = 2*mask-1 (mask {0,1}), ch1 = U[-1,1] noise",
            "output": "(N,64,64,1) tanh; mask = (y+1)/2 > 0.5",
            "kernel_layout": "HWIO",
            "padding": "reflect 3 (c7s1), reflect 1 (R); zero 1 (d64, d128 stride 2)",
            "upsample": "u64/u32: flax nn.ConvTranspose(features,(3,3),strides=(2,2),padding=((1,2),(1,2)),"
                        "transpose_kernel=False) == torch ConvTranspose2d(3,2,padding=1,output_padding=1)",
            "norm": "InstanceNorm, no affine params, biased var, eps 1e-5 (GroupNorm group_size=1, "
                    "use_scale=False, use_bias=False)",
            "n_blocks": 6, "ngf": 32, "torch_keys": src}
    if a.eval and os.path.exists(a.eval):
        e = json.load(open(a.eval))
        meta["eval"] = {k: e[k] for k in ("baseline", "noGAN", "distance", "adopt_G", "empty_ratio") if k in e}
        meta["eval"]["G"] = {k: v for k, v in e["G"].items() if k != "fake_detail"}
    blob["_meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    wpath = os.path.join(a.out, "G_flax.npz")
    np.savez(wpath, **blob)

    masks = (np.load(a.sim)["masks"] > 0).astype(np.uint8)
    area = masks.reshape(len(masks), -1).sum(1)
    order = np.argsort(area)
    pick = order[np.linspace(0, len(order) - 1, a.n).round().astype(int)]
    mask_in = masks[pick]
    noise = RF.sample_noise(np.random.default_rng(a.seed), mask_in.shape)
    with torch.no_grad():
        y_t = G(M.to_pm1(torch.from_numpy(mask_in.astype(np.float32))[:, None]),
                torch.from_numpy(noise)[:, None])[:, 0].numpy()
    x = RF.make_input(mask_in, noise)
    y_n = RF.Generator(wpath)(x)[..., 0]
    bt, bn = RF.binarize(y_t), RF.binarize(y_n)
    np.savez(os.path.join(a.out, "test_vectors.npz"), mask_in=(mask_in * 255).astype(np.uint8),
             noise=noise, out_tanh=y_t.astype(np.float32), out_binary=bt,
             _meta=np.array(json.dumps({"seed": a.seed, "source": "torch CPU float32",
                                        "mask_in": "{0,255} uint8", "out_binary": "{0,1} uint8",
                                        "ckpt_epoch": meta["epoch"]})))
    chk = {"ckpt": a.ckpt, "epoch": meta["epoch"], "n_vectors": int(a.n),
           "gate_px_range": [int(area[pick].min()), int(area[pick].max())],
           "numpy_vs_torch_max_abs_tanh": float(np.abs(y_t - y_n).max()),
           "numpy_vs_torch_flipped_px": int((bt != bn).sum()), "total_px": int(bt.size)}
    try:
        y_j = jax_forward({k: v for k, v in blob.items() if k != "_meta"}, x)[..., 0]
        chk["jax_lax_vs_torch_max_abs_tanh"] = float(np.abs(y_t - y_j).max())
        chk["jax_lax_vs_torch_flipped_px"] = int((RF.binarize(y_j) != bt).sum())
        import jax
        chk["jax_version"] = jax.__version__
    except ImportError as ex:
        chk["jax"] = f"not run: {ex}"
    json.dump(chk, open(os.path.join(a.out, "check.json"), "w"), indent=1)
    print(json.dumps(chk, indent=1))
    if chk["numpy_vs_torch_flipped_px"] or chk.get("jax_lax_vs_torch_flipped_px", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
