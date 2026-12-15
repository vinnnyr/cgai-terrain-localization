"""Continuous terrain h(x, y) from the DTM: the ground truth for the LiDAR simulator.

World frame: x = UTM easting, y = UTM northing, z = ellipsoidal height, all in metres.
The DTM is a grid of cell *centres*; row 0 is the north edge, so row index grows
southward (y decreases) while column index grows eastward (x increases).

Interpolation is bicubic cubic convolution (Keys 1981, a = -1/2): it passes through
the grid values, is C1 (continuous gradient), and reproduces quadratics exactly.
Queries whose 4x4 stencil touches nodata or the grid edge return NaN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from terrain_localization import open_ground as og


@dataclass
class Terrain:
    z: np.ndarray  # (rows, cols) heights, NaN where nodata
    left: float  # x of the grid's west edge (not the first cell centre)
    top: float  # y of the grid's north edge
    cell: float  # cell size, m
    open_mask: np.ndarray | None = None  # (DSM - DTM < max_veg) & measured

    @classmethod
    def from_geotiff(cls, dtm: Path = og.DTM, dsm: Path = og.DSM, max_veg: float = 0.3) -> Terrain:
        """Full-resolution DTM, plus the open-ground mask from DSM - DTM."""
        with rasterio.open(dtm) as t, rasterio.open(dsm) as s:
            assert t.transform == s.transform and t.crs == s.crs, "DTM/DSM grids differ"
            assert t.transform.b == t.transform.d == 0, "rotated grids not supported"
            assert abs(t.transform.a + t.transform.e) < 1e-9, "non-square cells"
            zt = t.read(1, masked=True)
            zs = s.read(1, masked=True)
            z = zt.astype(np.float64).filled(np.nan)
            open_mask = ((zs - zt) < max_veg).filled(False)
            return cls(z, t.transform.c, t.transform.f, t.transform.a, open_mask)

    def interior_mask(self, margin: float = 2.0) -> np.ndarray:
        """Open-ground mask eroded by `margin` metres (disk), for sampling robot poses."""
        r = max(1, round(margin / self.cell))
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        return ndimage.binary_erosion(self.open_mask, structure=x * x + y * y <= r * r)

    def cell_centre(self, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World (x, y) of cell centres; handy for tests and pose sampling."""
        return self.left + (col + 0.5) * self.cell, self.top - (row + 0.5) * self.cell

    # --- Checkpoint 1: you write these -------------------------------------------
    @staticmethod
    def kernel(t: np.ndarray, a: float = -0.5) -> np.ndarray:
        """Keys cubic convolution kernel W(t); W(0)=1, W(n)=0 for other integers."""
        t = np.abs(np.asarray(t, dtype=np.float64))
        inner = (a + 2.0) * t**3 - (a + 3.0) * t**2 + 1.0
        outer = a * t**3 - 5.0 * a * t**2 + 8.0 * a * t - 4.0 * a
        return np.where(t <= 1.0, inner, np.where(t < 2.0, outer, 0.0))

    @staticmethod
    def kernel_deriv(t: np.ndarray, a: float = -0.5) -> np.ndarray:
        """W'(t): odd, so sign(t) times the derivative w.r.t. |t|."""
        t = np.asarray(t, dtype=np.float64)
        s, t = np.sign(t), np.abs(t)
        inner = 3.0 * (a + 2.0) * t**2 - 2.0 * (a + 3.0) * t
        outer = 3.0 * a * t**2 - 10.0 * a * t + 8.0 * a
        return s * np.where(t <= 1.0, inner, np.where(t < 2.0, outer, 0.0))

    def _stencil(self, x: np.ndarray, y: np.ndarray, dv: bool, du: bool) -> np.ndarray:
        """sum_ij Wv(v-(r0+i)) Wu(u-(c0+j)) z[r0+i, c0+j]; W' on the axes flagged dv / du.

        (u, v) is the continuous (col, row) coordinate, cell centres at integers.
        NaN if the 4x4 stencil leaves the grid; NaN in z propagates through the sum.
        """
        x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        u = (x - self.left) / self.cell - 0.5
        v = (self.top - y) / self.cell - 0.5
        with np.errstate(invalid="ignore"):
            r0 = np.floor(v)
            c0 = np.floor(u)
        rows, cols = self.z.shape
        ok = (
            np.isfinite(r0)
            & np.isfinite(c0)
            & (r0 >= 1)
            & (r0 <= rows - 3)
            & (c0 >= 1)
            & (c0 <= cols - 3)
        )
        r0 = np.where(ok, r0, 1).astype(int)
        c0 = np.where(ok, c0, 1).astype(int)
        wv_f = self.kernel_deriv if dv else self.kernel
        wu_f = self.kernel_deriv if du else self.kernel
        out = np.zeros(x.shape)
        for i in range(-1, 3):
            wv = wv_f(v - (r0 + i))
            for j in range(-1, 3):
                out += wv * wu_f(u - (c0 + j)) * self.z[r0 + i, c0 + j]
        return np.where(ok, out, np.nan)

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """h(x, y) by bicubic cubic convolution. Any shape; x, y broadcast. NaN if invalid."""
        return self._stencil(x, y, dv=False, du=False)

    def slope_stats(self, mask: np.ndarray, chunk: int = 1_000_000) -> dict[str, float]:
        """|grad h| at the cell centres in `mask`: max (= L), p99, p99.9, NaN fraction.

        Also returns where the max is (x, y), so it can be looked up on the map.
        Cell centres only: between centres the interpolant can be slightly steeper.
        """
        r, c = np.nonzero(mask)
        slope = np.empty(len(r))
        for k in range(0, len(r), chunk):
            gx, gy = self.gradient(*self.cell_centre(r[k : k + chunk], c[k : k + chunk]))
            slope[k : k + chunk] = np.hypot(gx, gy)
        i = np.nanargmax(slope)
        x, y = self.cell_centre(r[i], c[i])
        return {
            "n": len(r),
            "nan_frac": float(np.isnan(slope).mean()),
            "max": float(slope[i]),
            "p99": float(np.nanpercentile(slope, 99)),
            "p99.9": float(np.nanpercentile(slope, 99.9)),
            "argmax_x": float(x),
            "argmax_y": float(y),
        }

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(dh/dx, dh/dy) in world units (m/m), same interpolant as `height`.

        x increases with u; y increases as v decreases (rows grow southward), hence the minus.
        """
        dh_dx = self._stencil(x, y, dv=False, du=True) / self.cell
        dh_dy = -self._stencil(x, y, dv=True, du=False) / self.cell
        return dh_dx, dh_dy
