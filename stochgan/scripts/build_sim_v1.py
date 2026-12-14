"""Sim side, v1: same sampling as v0, rendered through the real camera's FOV.

Identical to scripts/build_sim.py in every respect except where the camera
comes from: FOCAL_RATIO and the letterbox now come from configs/camera_v1.yaml
via render_v1/, which is a copy of the handoff renderer with that one constant
redirected. handoff/ itself is untouched.

Same state sampling (episode-stratified, >= --min-gap steps apart), each
flight's own ep_c_e, render(shrink=0) -> rolling shutter -> blank, empty frames
dropped, 3000 kept.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HANDOFF = os.path.join(ROOT, "handoff")
RENDER_V1 = os.path.join(ROOT, "render_v1")
sys.path.insert(0, RENDER_V1)       # must precede handoff so the patched copy wins
sys.path.insert(0, ROOT)

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402
import camera_cfg                                             # noqa: E402
from render_api import track_team44up, camera_position        # noqa: E402
from skydreamer_render import augment                         # noqa: E402
from skydreamer_render.render import (fov_valid, render_mask,  # noqa: E402
                                      FOCAL_RATIO)
from stochgan.sampling import stratified_indices             # noqa: E402
from stochgan.simcam import load_tilt, sample_camera         # noqa: E402


def render_gan_input(p, q, omega_b, c_e, rs_s, track, size, fov):
    """render (no erosion) -> rolling shutter -> FOV blank."""
    m = render_mask(camera_position(p, q), q, c_e, track, size, size, 0.0)
    m = augment.apply(m, omega_b, c_e, rs_s, jnp.array(False))
    return m * fov_valid(size, size, fov)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=os.path.join(HANDOFF, "data",
                                                     "flight_states_7k2.78M_team44up.npz"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-gap", type=int, default=30)
    ap.add_argument("--oversample", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--resample-camera", action="store_true",
                    help="draw c_e from --tilt-preset instead of each flight's ep_c_e")
    ap.add_argument("--tilt-preset", default=None,
                    help="preset name in configs/sim_tilt.yaml (default: its `default`)")
    ap.add_argument("--tilt-config", default=None)
    ap.add_argument("--exclude", default=None,
                    help="npz with a state_index array to hold out (e.g. the "
                         "training set) so an eval set is genuinely unseen")
    ap.add_argument("--exclude-margin", type=int, default=30,
                    help="also drop states within this many steps of an "
                         "excluded one; neighbours at 90 Hz are near-identical")
    ap.add_argument("--out", default="out/sim_v1/sim_masks.npz")
    a = ap.parse_args()

    size, fov = camera_cfg.IMAGE_SIZE, camera_cfg.FOV_DEG
    print(f"camera {camera_cfg.CONFIG_PATH}")
    print(f"  focal_ratio {FOCAL_RATIO:.6f} -> fx = fy = {FOCAL_RATIO * size:.4f} "
          f"at {size}x{size}")
    print(f"  fov {fov[0]:.2f} x {fov[1]:.2f} deg, "
          f"blank rows {camera_cfg.BLANK_ROWS}")

    batched = jax.jit(jax.vmap(render_gan_input,
                               in_axes=(0, 0, 0, 0, 0, None, None, None)),
                      static_argnums=(6, 7))     # size and fov must be concrete

    z = np.load(a.states)
    episode = z["episode"]
    n_ep = len(np.unique(episode))
    rng = np.random.default_rng(a.seed)

    per_ep = int(np.ceil(a.n * a.oversample / n_ep))
    idx = stratified_indices(episode, per_ep, a.min_gap, rng)
    if a.exclude:
        used = np.load(a.exclude)["state_index"]
        m = a.exclude_margin
        # nearest used index; anything within the margin is effectively seen
        order = np.sort(used)
        pos = np.clip(np.searchsorted(order, idx), 1, len(order) - 1)
        near = np.minimum(np.abs(idx - order[pos - 1]), np.abs(idx - order[pos]))
        keep = near > m
        print(f"\nexcluding {a.exclude} ({len(used)} states, +-{m}): "
              f"{(~keep).sum()} of {len(idx)} candidates dropped")
        idx = idx[keep]
    rng.shuffle(idx)
    idx = np.sort(idx[:int(a.n * a.oversample)])
    print(f"\n{n_ep} episodes, {per_ep}/episode -> {len(idx)} candidate states")

    ep = episode[idx]
    p, q, w = z["p"][idx], z["q"][idx], z["omega_b"][idx]
    rs = z["ep_rs_s"][ep]          # rolling shutter stays each flight's own

    tilt = load_tilt(a.tilt_preset, a.tilt_config)
    if a.resample_camera:
        # one draw per episode, not per frame: the mount does not move mid-flight
        eps = np.unique(ep)
        per_ep = np.asarray(sample_camera(jax.random.key(a.seed), len(eps), tilt))
        c_e = per_ep[np.searchsorted(eps, ep)]
        print(f"camera tilt preset '{tilt['name']}': pitch {tilt['pitch_deg']}, "
              f"roll {tilt['roll_deg']}, yaw {tilt['yaw_deg']} deg "
              f"-> resampled over {len(eps)} episodes")
    else:
        c_e = z["ep_c_e"][ep]      # each flight's own camera
        print(f"camera: each flight's own ep_c_e (preset '{tilt['name']}' not applied)")
    track = track_team44up()

    out = []
    for s in range(0, len(idx), a.batch):
        sl = slice(s, s + a.batch)
        out.append(np.asarray(batched(p[sl], q[sl], w[sl], c_e[sl], rs[sl],
                                      track, size, fov)))
    masks = (np.concatenate(out) > 0.5).astype(np.uint8)

    nonempty = masks.reshape(len(masks), -1).any(1)
    print(f"{(~nonempty).sum()} of {len(masks)} frames have no gate pixels -> dropped")
    masks, idx, ep = masks[nonempty], idx[nonempty], ep[nonempty]
    if len(masks) < a.n:
        raise SystemExit(f"only {len(masks)} non-empty frames, raise --oversample")

    c_e, rs = c_e[nonempty], rs[nonempty]
    sel = np.sort(rng.choice(len(masks), a.n, replace=False))
    masks, idx, ep, c_e, rs = masks[sel], idx[sel], ep[sel], c_e[sel], rs[sel]

    blank = masks[:, :camera_cfg.BLANK_ROWS].any() or masks[:, -camera_cfg.BLANK_ROWS:].any()
    assert not blank, "letterbox rows are not empty -- fov_valid did not apply"

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, masks=masks, state_index=idx, episode=ep,
                        c_e=c_e, rs_s=rs)
    pitch_deg = np.degrees(c_e[:, 1])
    meta = {"n": int(len(masks)), "episodes": int(len(np.unique(ep))),
            "min_gap_steps": a.min_gap, "seed": a.seed,
            "pipeline": "render(shrink=0) -> rolling_shutter -> fov_valid",
            "camera_config": camera_cfg.CONFIG_PATH,
            "focal_ratio": float(FOCAL_RATIO), "fx": float(FOCAL_RATIO * size),
            "fov_deg": list(fov), "blank_rows": camera_cfg.BLANK_ROWS,
            "resample_camera": bool(a.resample_camera),
            "tilt_preset": tilt["name"] if a.resample_camera else "ep_c_e",
            "tilt_ranges_deg": {k: tilt[k] for k in
                                ("pitch_deg", "roll_deg", "yaw_deg")}
            if a.resample_camera else None,
            "pitch_deg_actual": {"min": float(pitch_deg.min()),
                                 "max": float(pitch_deg.max()),
                                 "mean": float(pitch_deg.mean())}}
    print(f"camera pitch actually used: {pitch_deg.min():.1f} - "
          f"{pitch_deg.max():.1f} deg (mean {pitch_deg.mean():.1f})")
    with open(os.path.splitext(a.out)[0] + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {a.out}: {len(masks)} masks over {meta['episodes']} episodes")


if __name__ == "__main__":
    main()
