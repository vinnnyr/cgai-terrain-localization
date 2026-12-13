"""Ray marching against a height field h(x, y).

A ray p(t) = o + t d (|d| = 1, t in metres) hits the terrain where the vertical
gap f(t) = p_z(t) - h(p_x(t), p_y(t)) changes sign from + to -. Each step moves
t by f / sqrt(1 + L^2), L >= max |grad h|, which cannot cross the surface (see
notes.txt 11b); a minimum step makes the march terminate. Once f <= 0 the hit is
bracketed and refined by bisection.

`height` is any callable h(x, y) -> array, e.g. Terrain.height or an analytic
surface in tests. NaN from `height` means the ray left known terrain.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

HIT, MISS, INVALID = 0, 1, 2  # ray status

HeightFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


# --- Checkpoint 3: you write these -----------------------------------------------


def bisect_hit(
    height: HeightFn,
    origin: np.ndarray,
    direction: np.ndarray,
    t_lo: float,
    t_hi: float,
    tol: float = 1e-3,
) -> float:
    """Refine a bracket with f(t_lo) > 0 >= f(t_hi) until t_hi - t_lo < tol.

    Returns the midpoint of the final bracket (so the error is < tol / 2).
    """
    raise NotImplementedError


def march_ray(
    height: HeightFn,
    origin: np.ndarray,
    direction: np.ndarray,
    L: float,
    max_range: float,
    min_step: float = 0.01,
    tol: float = 1e-3,
) -> tuple[float, int]:
    """March one ray. Returns (t_hit, HIT), or (nan, MISS) / (nan, INVALID).

    origin: (3,) world point, must start above the terrain (f > 0), else INVALID.
    direction: (3,) unit vector.
    L: slope bound, >= max |grad h| anywhere the ray can go.
    max_range: MISS if no hit with t <= max_range.
    min_step: lower bound on the step, so the march ends near grazing surfaces.
    tol: bisection tolerance on t, metres.
    INVALID if `height` returns NaN before a hit (ray left known terrain).
    """
    raise NotImplementedError


# --- STUB, to be replaced by the vectorized marcher (checkpoint 4) -----------------


def stub_cast(height: HeightFn, step: float = 0.25):
    """Brute-force caster for developing the pipeline before the real marcher exists.

    Samples every `step` metres and linearly interpolates the first sign change. Not
    the method of the paper: it can tunnel through features narrower than `step`.
    """

    def cast(origin, dirs, max_range):
        n = len(dirs)
        f_prev = np.full(n, origin[2] - height(origin[0], origin[1]))
        t_hit = np.full(n, np.nan)
        status = np.full(n, MISS, np.uint8)
        active = np.ones(n, bool)
        for t in np.arange(step, max_range + step / 2, step):
            p = origin + t * dirs[active]
            f = p[:, 2] - height(p[:, 0], p[:, 1])
            ia = np.flatnonzero(active)
            bad, crossed = np.isnan(f), f <= 0
            status[ia[bad]] = INVALID
            w = f_prev[ia[crossed]] / (f_prev[ia[crossed]] - f[crossed])
            t_hit[ia[crossed]] = t - step + w * step
            status[ia[crossed]] = HIT
            f_prev[ia] = f
            active[ia[bad | crossed]] = False
            if not active.any():
                break
        return t_hit, status

    return cast
