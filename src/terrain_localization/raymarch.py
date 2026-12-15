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
    t_test = t_hi
    while (t_hi - t_lo) > tol:
        t_test = (t_hi + t_lo) / 2.0
        test_point = origin + (t_test * direction)
        h_test = height(test_point[0], test_point[1])
        if (test_point[2] - h_test) > 0:
            t_lo = t_test
        else:
            t_hi = t_test
    return (t_hi + t_lo) / 2.0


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

    def gap(t):
        p = origin + (t * direction)
        return p[2] - height(p[0], p[1])

    limit_factor = 1 / np.sqrt(
        1.0 + L**2
    )  # this is how much we can be off based when height marching v.s distance based ray marching
    t, f = 0.0, gap(0.0)

    if not gap(0.0) > 0.0:
        return np.nan, INVALID

    while t < max_range:
        step = limit_factor * f
        t_next = min(t + max(step, min_step), max_range)
        f_next = gap(t_next)
        if np.isnan(f_next):
            return np.nan, INVALID
        if f_next <= 0.0:
            return bisect_hit(height, origin, direction, t, t_next, tol), HIT
        t, f = t_next, f_next
    return np.nan, MISS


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


# --- Per-tile slope bound (checkpoint 4) ---------------------------------------------


class SlopeTiles:
    """Local slope bound L(x, y) on square tiles, safe for one step from (x, y).

    L_tile = max |grad h| over the tile's cell centres; each tile then takes the
    max over itself and its 8 neighbours (dilation by one tile), times `margin`.
    A step is also capped at `tile` metres, so it ends inside that 3 x 3 block and
    the bound holds along the whole step. Tiles with no data get the global max.
    """

    def __init__(self, terrain, tile: float = 8.0, margin: float = 1.1, chunk: int = 1_000_000):
        from scipy import ndimage

        self.terrain, self.tile = terrain, tile
        k = max(1, round(tile / terrain.cell))  # cells per tile
        rows, cols = terrain.z.shape
        tr, tc = -(-rows // k), -(-cols // k)
        tmax = np.full(tr * tc, -np.inf)
        r, c = np.nonzero(np.isfinite(terrain.z))
        for i in range(0, len(r), chunk):
            rr, cc = r[i : i + chunk], c[i : i + chunk]
            gx, gy = terrain.gradient(*terrain.cell_centre(rr, cc))
            s = np.hypot(gx, gy)
            ok = np.isfinite(s)
            np.maximum.at(tmax, (rr[ok] // k) * tc + cc[ok] // k, s[ok])
        tmax = tmax.reshape(tr, tc)
        self.global_max = float(tmax[np.isfinite(tmax)].max())
        tmax[~np.isfinite(tmax)] = self.global_max
        self.L = margin * ndimage.maximum_filter(tmax, size=3, mode="nearest")
        self.k = k

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        t = self.terrain
        r = np.floor((t.top - y) / (t.cell * self.k)).astype(int)
        c = np.floor((x - t.left) / (t.cell * self.k)).astype(int)
        ok = (r >= 0) & (r < self.L.shape[0]) & (c >= 0) & (c < self.L.shape[1])
        out = np.full(np.shape(x), self.L.max())
        out[ok] = self.L[r[ok], c[ok]]
        return out
