"""E1 evaluation: map height and slope error against the DTM, binned by how many
mapping points fell in each 0.25 m cell.

The evaluation grid is fixed per region: the centres of the 0.25 m cells of the
60 x 60 m square, kept where the ground truth is defined and the ground is open
(DSM - DTM < 0.3 m). Non-open ground (trees, buildings) is excluded because the
simulator drops hits there, so no map can know it.

Points per cell, not distance to the nearest mapping position: the sensor is
blind within ~1.8 m of itself, so the ground nearest a mapping position is the
most sparsely observed, and distance would invert the real trend.

Per bin (and overall) the result holds sums, so bins can be pooled across runs:
  n, n_ok           evaluation points; those where the map gave finite values
  sse_height        sum (h_map - h_true)^2, m^2
  sum_height        sum (h_map - h_true), m
  sse_gradient      sum |grad_map - grad_true|^2
  sum_slope_err     sum |atan|grad_map| - atan|grad_true||, degrees
and the derived height_rmse (m), height_bias (m), gradient_rmse, slope_angle_mae (deg).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from terrain_localization.maps import HeightMap
from terrain_localization.regions import Region
from terrain_localization.terrain import Terrain

CELL = 0.25  # m, evaluation and density cell
# Points-per-cell bins: [lo, hi) on counts; the first bin is cells with no points.
DENSITY_EDGES = np.array([0, 1, 3, 6, 11, 21, 51, 101, 201, np.inf])
DENSITY_LABELS = ["0", "1-2", "3-5", "6-10", "11-20", "21-50", "51-100", "101-200", ">200"]


@dataclass
class EvalGrid:
    region: Region
    x: np.ndarray
    y: np.ndarray
    h: np.ndarray  # ground-truth height
    gx: np.ndarray
    gy: np.ndarray
    cell: np.ndarray  # flat index of each point's 0.25 m cell in the region


def eval_grid(terrain: Terrain, region: Region) -> EvalGrid:
    k = int(round(region.size / CELL))
    g = (np.arange(k) + 0.5) * CELL
    x, y = np.meshgrid(region.x0 + g, region.y0 + g)
    cell = (np.arange(k)[:, None] * k + np.arange(k)[None, :]).ravel()  # row = y index
    x, y = x.ravel(), y.ravel()
    h = terrain.height(x, y)
    gx, gy = terrain.gradient(x, y)
    r = np.floor((terrain.top - y) / terrain.cell).astype(int)
    c = np.floor((x - terrain.left) / terrain.cell).astype(int)
    keep = np.isfinite(h) & np.isfinite(gx) & terrain.open_mask[r, c]
    return EvalGrid(region, x[keep], y[keep], h[keep], gx[keep], gy[keep], cell[keep])


def points_per_cell(points: np.ndarray, grid: EvalGrid) -> np.ndarray:
    """Mapping points in each evaluation point's 0.25 m cell."""
    reg = grid.region
    k = int(round(reg.size / CELL))
    inside = reg.contains(points[:, 0], points[:, 1])
    ix = ((points[inside, 0] - reg.x0) / CELL).astype(int).clip(0, k - 1)
    iy = ((points[inside, 1] - reg.y0) / CELL).astype(int).clip(0, k - 1)
    counts = np.bincount(iy * k + ix, minlength=k * k)
    return counts[grid.cell]


def _sums(dh, dg2, dang, sel) -> dict:
    ok = sel & np.isfinite(dh) & np.isfinite(dg2)
    return {
        "n": int(sel.sum()),
        "n_ok": int(ok.sum()),
        "sse_height": float(np.sum(dh[ok] ** 2)),
        "sum_height": float(np.sum(dh[ok])),
        "sse_gradient": float(np.sum(dg2[ok])),
        "sum_slope_err": float(np.sum(dang[ok])),
    }


def derive(s: dict) -> dict:
    """Add the RMSE / bias / MAE fields to a dict of sums (NaN if empty)."""
    n = s["n_ok"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return s | {
            "height_rmse": float(np.sqrt(s["sse_height"] / n)) if n else np.nan,
            "height_bias": float(s["sum_height"] / n) if n else np.nan,
            "gradient_rmse": float(np.sqrt(s["sse_gradient"] / n)) if n else np.nan,
            "slope_angle_mae": float(s["sum_slope_err"] / n) if n else np.nan,
        }


def pool(bins: list[dict]) -> dict:
    keys = ("n", "n_ok", "sse_height", "sum_height", "sse_gradient", "sum_slope_err")
    return derive({k: sum(b[k] for b in bins) for k in keys})


def evaluate(m: HeightMap, grid: EvalGrid, density: np.ndarray) -> dict:
    """Overall and per-density-bin errors of map `m` on `grid`.

    density: points per cell at each evaluation point (points_per_cell).
    """
    h = m.height(grid.x, grid.y)
    gx, gy = m.gradient(grid.x, grid.y)
    dh = h - grid.h
    dg2 = (gx - grid.gx) ** 2 + (gy - grid.gy) ** 2
    dang = np.degrees(np.abs(np.arctan(np.hypot(gx, gy)) - np.arctan(np.hypot(grid.gx, grid.gy))))
    b = np.digitize(density, DENSITY_EDGES) - 1
    return {
        "all": derive(_sums(dh, dg2, dang, np.ones_like(dh, bool))),
        "by_density": [derive(_sums(dh, dg2, dang, b == i)) for i in range(len(DENSITY_LABELS))],
        "density_labels": DENSITY_LABELS,
    }
