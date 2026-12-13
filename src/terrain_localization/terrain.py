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

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """h(x, y) by bicubic cubic convolution. Any shape; x, y broadcast. NaN if invalid."""
        raise NotImplementedError

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(dh/dx, dh/dy) in world units (m/m), same interpolant as `height`."""
        raise NotImplementedError
