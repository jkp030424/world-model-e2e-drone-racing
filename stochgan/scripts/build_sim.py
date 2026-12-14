"""Sim side of the GAN's training pair: ~3000 64x64 masks.

The GAN input is the render with NO erosion, then rolling shutter, then the FOV
blank -- paper II-F order is rolling shutter -> erosion -> GAN, so the generator
is what stands in for erosion and everything else the real sensor does.

Consecutive 90 Hz steps are nearly identical, so frames are drawn
episode-stratified: each flight is cut into equal segments and one step is taken
from each, with a guaranteed gap between picks. The camera extrinsics are each
flight's own ep_c_e (never resampled).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HANDOFF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "handoff")
sys.path.insert(0, HANDOFF)
sys.path.insert(0, os.path.dirname(HANDOFF))

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402
from render_api import track_team44up, camera_position        # noqa: E402
from skydreamer_render import augment                         # noqa: E402
from skydreamer_render.render import fov_valid, render_mask   # noqa: E402

CAM_FOV = (114.6, 92.15)


def render_gan_input(p, q, omega_b, c_e, rs_s, track, size=64):
    """render (no erosion) -> rolling shutter -> FOV blank."""
    m = render_mask(camera_position(p, q), q, c_e, track, size, size, 0.0)
    m = augment.apply(m, omega_b, c_e, rs_s, jnp.array(False))
    return m * fov_valid(size, size, CAM_FOV)


_batch = jax.jit(jax.vmap(render_gan_input, in_axes=(0, 0, 0, 0, 0, None)))


# moved to stochgan/sampling.py so build_sim_v1 draws the same states
from stochgan.sampling import stratified_indices              # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=os.path.join(HANDOFF, "data",
                                                     "flight_states_7k2.78M_team44up.npz"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-gap", type=int, default=30, help="steps between picks (90 Hz)")
    ap.add_argument("--oversample", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--out", default="out/sim/sim_masks.npz")
    a = ap.parse_args()

    z = np.load(a.states)
    episode = z["episode"]
    n_ep = len(np.unique(episode))
    rng = np.random.default_rng(a.seed)

    per_ep = int(np.ceil(a.n * a.oversample / n_ep))
    idx = stratified_indices(episode, per_ep, a.min_gap, rng)
    rng.shuffle(idx)
    idx = np.sort(idx[:int(a.n * a.oversample)])
    print(f"{n_ep} episodes, {per_ep}/episode -> {len(idx)} candidate states")

    ep = episode[idx]
    p, q, w = z["p"][idx], z["q"][idx], z["omega_b"][idx]
    c_e = z["ep_c_e"][ep]          # each flight's own camera, never resampled
    rs = z["ep_rs_s"][ep]
    track = track_team44up()

    out = []
    for s in range(0, len(idx), a.batch):
        sl = slice(s, s + a.batch)
        out.append(np.asarray(_batch(p[sl], q[sl], w[sl], c_e[sl], rs[sl], track)))
    masks = (np.concatenate(out) > 0.5).astype(np.uint8)

    nonempty = masks.reshape(len(masks), -1).any(1)
    print(f"{(~nonempty).sum()} of {len(masks)} frames have no gate pixels -> dropped")
    masks, idx, ep = masks[nonempty], idx[nonempty], ep[nonempty]
    if len(masks) < a.n:
        raise SystemExit(f"only {len(masks)} non-empty frames, raise --oversample")

    sel = np.sort(rng.choice(len(masks), a.n, replace=False))
    masks, idx, ep = masks[sel], idx[sel], ep[sel]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, masks=masks, state_index=idx, episode=ep,
                        c_e=z["ep_c_e"][ep], rs_s=z["ep_rs_s"][ep])
    meta = {"n": int(len(masks)), "episodes": int(len(np.unique(ep))),
            "min_gap_steps": a.min_gap, "seed": a.seed,
            "pipeline": "render(shrink=0) -> rolling_shutter -> fov_valid",
            "fov_deg": list(CAM_FOV), "resample_camera": False}
    with open(os.path.splitext(a.out)[0] + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {a.out}: {len(masks)} masks over {meta['episodes']} episodes")


if __name__ == "__main__":
    main()
