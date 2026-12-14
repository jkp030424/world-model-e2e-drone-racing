"""Simulator camera mounting (c_e) drawn from a named tilt preset.

One source for both the renderer copy's CAM_* constants and the dataset
builder, so a preset change cannot apply to one and not the other.

c_e is [roll, pitch, yaw] in radians, body->camera, applied psi->theta->phi.
"""

from __future__ import annotations

import os

import numpy as np
import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILT_CONFIG = os.environ.get("STOCHGAN_TILT_CONFIG",
                             os.path.join(_ROOT, "configs", "sim_tilt.yaml"))


def load_tilt(preset: str | None = None, path: str | None = None) -> dict:
    """Resolve a preset to {name, pitch_deg, roll_deg, yaw_deg}."""
    cfg = yaml.safe_load(open(path or TILT_CONFIG))
    name = preset or os.environ.get("STOCHGAN_TILT") or cfg["default"]
    if name not in cfg["presets"]:
        raise KeyError(f"tilt preset {name!r} not in {path or TILT_CONFIG}; "
                       f"have {sorted(cfg['presets'])}")
    t = dict(cfg["presets"][name])
    t["name"] = name
    return t


def sample_camera(key, n: int, tilt: dict):
    """(n, 3) rad, uniform in the preset's ranges.

    Same draw order and distribution as render_api.sample_camera; only where
    the bounds come from differs, so `--resample-camera` output stays
    comparable with the simulator's own.
    """
    import jax

    lo = np.radians([tilt["roll_deg"][0], tilt["pitch_deg"][0], tilt["yaw_deg"][0]])
    hi = np.radians([tilt["roll_deg"][1], tilt["pitch_deg"][1], tilt["yaw_deg"][1]])
    return jax.random.uniform(key, (n, 3), minval=lo, maxval=hi)
