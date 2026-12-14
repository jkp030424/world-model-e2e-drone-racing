"""test_vectors.npz: 16 inputs, fixed noise, and the output all three ways.

The point of the file is that Boseong's JAX port can be checked without
trusting anything in this repo: load the vectors, run the port, compare. So the
numbers in it have to be produced by something other than the port, and agree
with the PyTorch training code they came from.

Both checks run here:

  torch (CPU)  the training code itself, float32 on the CPU -- not MPS, whose
               float32 reductions differ from the CPU's by ~1e-6 and would bake
               an accelerator's rounding into the reference
  numpy        scripts_v2/reference_forward.py, the dependency-free definition

The noise is drawn in numpy and handed to BOTH, so the comparison is of the
arithmetic and not of two different random streams. np.random.default_rng is
reproducible across versions and platforms; torch.randn is not, which is why
the vectors carry the noise array rather than a seed.

Writes out/v2/handoff_v2/test_vectors.npz (mask_in, noise, out_tanh,
out_binary, out_despeckled, plus _meta).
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
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))

import reference_forward as RF                              # noqa: E402
from stochgan import models                                 # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="the exported G_flax.npz")
    ap.add_argument("--sim", default="out/v2/sim_t30_eval/sim_masks.npz")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20251117)
    ap.add_argument("--despeckle", action="store_true",
                    help="record the de-speckled output too (set this if the "
                         "shipped pipeline uses the post-process)")
    ap.add_argument("--min-neighbours", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    # pick a spread of inputs rather than the first 16: the vectors should
    # exercise a busy frame and a quiet one, not whatever the file starts with
    masks = np.load(a.sim)["masks"]
    area = (masks.reshape(len(masks), -1) > 0).sum(1)
    order = np.argsort(area)
    pick = order[np.linspace(0, len(order) - 1, a.n).round().astype(int)]
    mask_in = masks[pick].astype(np.uint8)
    print(f"{a.sim}: {a.n} frames spanning {area[pick].min()}-"
          f"{area[pick].max()} gate pixels")

    rng = np.random.default_rng(a.seed)
    noise = RF.sample_noise(rng, mask_in.shape)

    # ---- torch, CPU, with that exact noise ----
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    G = models.NoisyGenerator(ngf=ar.get("ngf", 32), n_blocks=ar.get("blocks", 6))
    G.load_state_dict(ck["G"])
    G.eval()
    with torch.no_grad():
        x = models.to_pm1(torch.from_numpy(mask_in.astype(np.float32)).unsqueeze(1))
        z = torch.from_numpy(noise).unsqueeze(1)
        y_t = G(x, z)[:, 0].numpy()
    print(f"{a.ckpt}: epoch {ck.get('epoch')}, torch CPU forward done")

    # ---- numpy reference ----
    Gn = RF.Generator(a.weights)
    y_n = Gn(RF.make_input(mask_in, noise))[..., 0]

    d = float(np.abs(y_t - y_n).max())
    bt, bn = RF.binarize(y_t), RF.binarize(y_n)
    flip = int((bt != bn).sum())
    print(f"\ntorch CPU vs numpy reference")
    print(f"  max |tanh difference|        {d:.3e}")
    print(f"  flipped pixels at 0.5        {flip} / {bt.size}")
    if flip:
        raise SystemExit("numpy reference disagrees with torch -- not writing "
                         "vectors until that is understood")

    out = {"mask_in": mask_in, "noise": noise,
           "out_tanh": y_t.astype(np.float32), "out_binary": bt.astype(np.uint8)}
    if a.despeckle:
        out["out_despeckled"] = RF.despeckle(bt, a.min_neighbours).astype(np.uint8)
        removed = int(bt.sum() - out["out_despeckled"].sum())
        print(f"  de-speckle removed           {removed} of {int(bt.sum())} "
              f"white pixels")

    meta = {"source_ckpt": os.path.abspath(a.ckpt),
            "weights": os.path.basename(a.weights),
            "epoch": int(ck.get("epoch", -1)),
            "sim_masks": a.sim, "n": int(a.n), "noise_seed": a.seed,
            "noise_rng": "numpy.random.default_rng(seed).uniform(-1, 1)",
            "produced_by": "torch float32 on CPU (not MPS)",
            "numpy_reference_max_abs_diff": d,
            "binarise": "(tanh_output + 1) / 2 > 0.5",
            "despeckle": ({"min_neighbours": a.min_neighbours,
                           "kernel": "ones((3,3)) with centre 0, one pass"}
                          if a.despeckle else None),
            "layout": "mask_in/noise/out_* are (N, 64, 64); the network input is "
                      "stack([mask*2-1, noise], axis=-1) -> (N, 64, 64, 2)"}
    out["_meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(a.out, **out)
    print(f"\nwrote {a.out}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
