"""State sampling shared by the sim builders, so v0 and v1 cannot drift apart.

Lifted verbatim out of scripts/build_sim.py when v1 needed the same draw; the
two versions must sample identically for the v0/v1 comparison to mean anything.
"""

from __future__ import annotations

import numpy as np


def stratified_indices(episode: np.ndarray, per_ep: int, min_gap: int,
                       rng: np.random.Generator) -> np.ndarray:
    """One index per equal-length segment of each episode, >= min_gap apart.

    Picking inside [a, b - min_gap) makes the guarantee hold across the segment
    boundary too, since the next pick starts at b.
    """
    picks = []
    for ep in np.unique(episode):
        idx = np.flatnonzero(episode == ep)
        n = len(idx)
        k = min(per_ep, max(1, n // min_gap))
        edges = np.linspace(0, n, k + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            hi = b - min_gap if b - a > min_gap else b
            picks.append(idx[rng.integers(a, max(a + 1, hi))])
    return np.array(sorted(picks))
