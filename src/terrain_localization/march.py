"""Vectorized ray marcher: every ray of a scan at once (checkpoint 4).

Same algorithm as raymarch.march_ray / bisect_hit (written by me, one ray at a
time), run on arrays: each iteration advances every still-active ray by
    step = clip(f / sqrt(1 + L(x, y)^2), min_step, max_step)
where L(x, y) is a local slope bound (raymarch.SlopeTiles) and max_step is its
tile size, so the bound is valid along the whole step. Rays end as
  - INVALID  the terrain at the new point is unknown (NaN),
  - bracketed  f <= 0: [t, t_next] contains the hit, refined by bisection,
  - MISS     reached max_range, or points upward above the highest terrain.
Bisection then runs on all bracketed rays together.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from terrain_localization.raymarch import HIT, INVALID, MISS, HeightFn

SlopeFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def march_rays(
    height: HeightFn,
    origin: np.ndarray,
    dirs: np.ndarray,
    L: SlopeFn | float,
    max_range: float,
    min_step: float = 0.01,
    max_step: float = np.inf,
    tol: float = 1e-3,
    z_max: float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """March rays from one origin (3,) along unit dirs (N, 3).

    L: constant slope bound, or a function L(x, y) valid for one step of length
    <= max_step from (x, y). z_max: highest terrain anywhere (early miss for rays
    going up above it). Returns t (N,) (NaN unless HIT) and status (N,) uint8.
    """
    n = len(dirs)
    L_at = (lambda x, y: np.full(np.shape(x), float(L))) if np.isscalar(L) else L
    t_hit = np.full(n, np.nan)
    status = np.full(n, MISS, np.uint8)
    f0 = origin[2] - height(origin[0], origin[1])
    if not f0 > 0:
        status[:] = INVALID
        return t_hit, status

    def gap(idx, t):
        p = origin + t[:, None] * dirs[idx]
        return p[:, 2] - height(p[:, 0], p[:, 1]), p

    idx = np.arange(n)  # active rays
    t = np.zeros(n)
    f = np.full(n, f0)
    lo, hi, bidx = [], [], []  # brackets for bisection
    going_up = dirs[:, 2] >= 0
    while len(idx):
        p = origin + t[:, None] * dirs[idx]
        k = np.sqrt(1.0 + L_at(p[:, 0], p[:, 1]) ** 2)
        step = np.clip(f / k, min_step, max_step)
        t_next = np.minimum(t + step, max_range)
        f_next, p_next = gap(idx, t_next)

        # Going up above the highest terrain: can never hit, even over nodata.
        done = going_up[idx] & (p_next[:, 2] > z_max)
        bad = ~done & np.isnan(f_next)
        crossed = ~done & ~bad & (f_next <= 0)
        done |= ~bad & ~crossed & (t_next >= max_range)
        status[idx[bad]] = INVALID
        lo.append(t[crossed]), hi.append(t_next[crossed]), bidx.append(idx[crossed])
        # `done` rays keep the MISS status they started with.
        keep = ~(bad | crossed | done)
        idx, t, f = idx[keep], t_next[keep], f_next[keep]

    if bidx:
        bidx = np.concatenate(bidx)
        lo, hi = np.concatenate(lo), np.concatenate(hi)
        while len(bidx) and (hi - lo).max() >= tol:
            mid = 0.5 * (lo + hi)
            f_mid, _ = gap(bidx, mid)
            above = f_mid > 0
            lo = np.where(above, mid, lo)
            hi = np.where(above, hi, mid)
        t_hit[bidx] = 0.5 * (lo + hi)
        status[bidx] = HIT
    return t_hit, status
