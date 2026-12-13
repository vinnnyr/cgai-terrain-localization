"""E1 evaluation: map height and slope error against the DTM, by distance to the
nearest mapping position.

The evaluation grid is fixed per region: cell centres every `spacing` metres inside
the 60 x 60 m square, kept where the ground truth is defined and the ground is
open (DSM - DTM < 0.3 m). Non-open ground (trees, buildings) is excluded because
the simulator drops hits there, so no map can know it.

Metrics per distance bin:
  height_rmse        sqrt(mean((h_map - h_true)^2)), m
  height_bias        mean(h_map - h_true), m
  gradient_rmse      sqrt(mean(|grad_map - grad_true|^2)), m/m (vector error)
  slope_angle_mae    mean |atan|grad_map| - atan|grad_true||, degrees
  n, n_nan           evaluation points, and those where the map returned NaN
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from terrain_localization.maps import HeightMap, nearest_position_distance
from terrain_localization.regions import Region
from terrain_localization.terrain import Terrain

DISTANCE_EDGES = np.arange(0.0, 4.01, 0.5)  # m; a 5 m grid puts every point within 3.54 m


@dataclass
class EvalGrid:
    x: np.ndarray
    y: np.ndarray
    h: np.ndarray  # ground-truth height
    gx: np.ndarray
    gy: np.ndarray
    distance: np.ndarray  # to the nearest mapping position, m


def eval_grid(
    terrain: Terrain, region: Region, positions: np.ndarray, spacing: float = 0.25
) -> EvalGrid:
    g = np.arange(spacing / 2, region.size, spacing)
    x, y = np.meshgrid(region.x0 + g, region.y0 + g)
    x, y = x.ravel(), y.ravel()
    h = terrain.height(x, y)
    gx, gy = terrain.gradient(x, y)
    r = np.floor((terrain.top - y) / terrain.cell).astype(int)
    c = np.floor((x - terrain.left) / terrain.cell).astype(int)
    keep = np.isfinite(h) & np.isfinite(gx) & terrain.open_mask[r, c]
    x, y = x[keep], y[keep]
    return EvalGrid(x, y, h[keep], gx[keep], gy[keep], nearest_position_distance(positions, x, y))


def evaluate(m: HeightMap, grid: EvalGrid, edges: np.ndarray = DISTANCE_EDGES) -> dict:
    """Overall and per-distance-bin errors of map `m` on `grid`."""
    h = m.height(grid.x, grid.y)
    gx, gy = m.gradient(grid.x, grid.y)
    dh = h - grid.h
    dg2 = (gx - grid.gx) ** 2 + (gy - grid.gy) ** 2
    dang = np.degrees(np.abs(np.arctan(np.hypot(gx, gy)) - np.arctan(np.hypot(grid.gx, grid.gy))))

    def stats(sel):
        ok = sel & np.isfinite(dh) & np.isfinite(dg2)
        if not ok.any():
            return {"n": int(sel.sum()), "n_nan": int(sel.sum())}
        return {
            "n": int(sel.sum()),
            "n_nan": int((sel & ~ok).sum()),
            "height_rmse": float(np.sqrt(np.mean(dh[ok] ** 2))),
            "height_bias": float(np.mean(dh[ok])),
            "gradient_rmse": float(np.sqrt(np.mean(dg2[ok]))),
            "slope_angle_mae": float(np.mean(dang[ok])),
        }

    bins = np.digitize(grid.distance, edges) - 1
    return {
        "all": stats(np.ones_like(dh, bool)),
        "edges": edges.tolist(),
        "by_distance": [stats(bins == b) for b in range(len(edges) - 1)],
    }
