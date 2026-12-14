"""Export G (and optionally F) to an npz laid out the way Flax wants it.

PyTorch stores conv kernels as (out, in, kh, kw); Flax `nn.Conv` expects
(kh, kw, in, out). Doing the transpose here rather than in the port means the
npz can be loaded with a plain dict lookup and no shape guessing -- and if the
transpose is wrong it is wrong in one place, under test, instead of silently
producing a rotated kernel on the other side.

InstanceNorm(affine=True) maps to Flax `nn.GroupNorm(num_groups=C)`, whose
scale/bias are 1-D of length C -- same layout, copied through unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import models                      # noqa: E402


def convert(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        a = v.detach().cpu().numpy()
        if k.endswith(".weight") and a.ndim == 4:      # conv kernel: OIHW -> HWIO
            a = a.transpose(2, 3, 1, 0)
        out[k] = a
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v0/last.pt")
    ap.add_argument("--out", default="runs/v0/G_flax.npz")
    ap.add_argument("--include-f", action="store_true",
                    help="also export the B->A generator (not needed at deploy)")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    blob = {f"G/{k}": v for k, v in convert(ck["G"]).items()}
    if a.include_f:
        blob.update({f"F/{k}": v for k, v in convert(ck["F"]).items()})

    # Carry the training data's provenance into the weights file. A generator
    # is only valid for the camera and mounting it was trained under, and that
    # is impossible to recover from the tensors alone.
    train = {}
    sim_path = (ck.get("args") or {}).get("sim")
    if sim_path:
        sm = os.path.splitext(sim_path)[0] + "_meta.json"
        if os.path.exists(sm):
            s = json.load(open(sm))
            train = {k: s.get(k) for k in
                     ("camera_config", "focal_ratio", "fx", "fov_deg",
                      "blank_rows", "tilt_preset", "tilt_ranges_deg",
                      "pitch_deg_actual", "resample_camera")}
            train["sim_masks"] = sim_path
        else:
            train = {"sim_masks": sim_path, "note": f"{sm} not found"}
    train["real_masks"] = (ck.get("args") or {}).get("real")

    meta = {"source": os.path.abspath(a.ckpt), "epoch": int(ck.get("epoch", -1)),
            "trained_on": train,
            "conv_layout": "HWIO (kh, kw, in_ch, out_ch)",
            "norm": "InstanceNorm(affine) == flax.linen.GroupNorm(num_groups=C)",
            "upsample": "nearest x2 then 3x3 stride-1 conv (no ConvTranspose)",
            "padding": "reflect, k//2 on every conv",
            "input": "concat([mask_in_[-1,1], noise_U(-1,1)], axis=channel) -> 2 ch",
            "output": "tanh in [-1,1]; binarise at (y+1)/2 > 0.5",
            "ngf": ar.get("ngf", 32), "n_blocks": ar.get("blocks", 6)}
    blob["_meta"] = np.array(json.dumps(meta))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **blob)

    # round-trip check: transposing back must reproduce the torch state dict
    z = np.load(a.out, allow_pickle=False)
    G = models.NoisyGenerator(ngf=meta["ngf"], n_blocks=meta["n_blocks"])
    G.load_state_dict(ck["G"])
    bad = []
    for k, v in G.state_dict().items():
        a_ = z[f"G/{k}"]
        if a_.ndim == 4:
            a_ = a_.transpose(3, 2, 0, 1)
        if not np.array_equal(a_, v.numpy()):
            bad.append(k)
    print(f"{a.out}: {len(z.files) - 1} arrays, "
          f"{sum(z[k].size for k in z.files if k != '_meta')} params, "
          f"round-trip {'OK' if not bad else 'MISMATCH ' + str(bad)}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
