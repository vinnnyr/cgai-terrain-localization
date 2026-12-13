"""E1 maps: region data loading, the grid baseline, and the neural-field interface.

Any map exposes the same two methods as Terrain:
    height(x, y)   -> h, NaN where the map has no answer
    gradient(x, y) -> (dh/dx, dh/dy)
in world coordinates (UTM metres), so the E1 evaluation treats every map alike.

Mapping points are built with the NOISY poses (what a real mapper would know);
the ground truth is the DTM, through Terrain's bicubic interpolant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.interpolate import griddata

from terrain_localization.frames import rotation
from terrain_localization.husky import Husky
from terrain_localization.regions import Region
from terrain_localization.terrain import Terrain

REGIONS_DIR = Path("data/processed/regions")
REGION_NAMES = ("flat", "bumpy", "green", "sloped")


class HeightMap(Protocol):
    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray: ...

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


# --- Data loading -----------------------------------------------------------------------


@dataclass
class RegionData:
    name: str
    region: Region
    points: np.ndarray  # (M, 3) world mapping points, built with the noisy poses
    positions: np.ndarray  # (n, 2) mapping positions (true)
    point_position: np.ndarray  # (M,) index into `positions` of each point's scan
    base_spacing: float  # m, spacing of the mapping position grid

    def subset(self, spacing: float) -> np.ndarray:
        """Points from the mapping positions on a coarser grid: every
        (spacing / base_spacing)-th position in x and y (same subset for every map)."""
        step = int(round(spacing / self.base_spacing))
        g = np.round(
            (self.positions - [self.region.x0, self.region.y0]) / self.base_spacing - 0.5
        ).astype(int)
        keep_pos = (g[:, 0] % step == 0) & (g[:, 1] % step == 0)
        return self.points[keep_pos[self.point_position]]


def scan_to_world(s: dict, poses: np.ndarray, robot: Husky) -> tuple[np.ndarray, np.ndarray]:
    """Sensor-frame points of every scan -> world, with the given (N, 6) body poses."""
    pts, idx = [], []
    for i, pose in enumerate(poses):
        a, b = s["scan_offsets"][i], s["scan_offsets"][i + 1]
        R = rotation(*pose[3:])
        pts.append(pose[:3] + (s["points_sensor"][a:b].astype(np.float64) + robot.mount) @ R.T)
        idx.append(np.full(b - a, i, np.int32))
    return np.concatenate(pts), np.concatenate(idx)


def load_region(name: str, directory: Path = REGIONS_DIR) -> RegionData:
    s = dict(np.load(directory / f"{name}_mapping.npz"))
    params = json.loads(str(s["params_json"]))
    robot = Husky(**params["husky"])
    pts, idx = scan_to_world(s, s["poses_noisy"], robot)
    return RegionData(
        name,
        Region(**params["region"]),
        pts,
        s["positions"],
        s["position_index"][idx],
        params["grid_spacing"],
    )


# --- Grid baseline ----------------------------------------------------------------------


class GridMap:
    """Mean height of the points in each cell; empty cells filled by interpolation.

    The grid covers the region plus `margin` metres on each side (so queries at the
    region edge have a full bicubic stencil). Empty cells are filled by linear
    interpolation (Delaunay) of the filled cell centres, and nearest-neighbour
    outside their convex hull. height / gradient then use the same Keys bicubic
    interpolant as the ground truth, so the comparison is grid vs. grid.
    """

    def __init__(self, points: np.ndarray, region: Region, cell: float = 0.25, margin: float = 2.0):
        self.cell, self.region = cell, region
        left, top = region.x0 - margin, region.y0 + region.size + margin
        n = int(round((region.size + 2 * margin) / cell))
        c = np.floor((points[:, 0] - left) / cell).astype(int)
        r = np.floor((top - points[:, 1]) / cell).astype(int)
        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        flat = r[ok] * n + c[ok]
        count = np.bincount(flat, minlength=n * n)
        total = np.bincount(flat, weights=points[ok, 2], minlength=n * n)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (total / count).reshape(n, n)
        self.count = count.reshape(n, n)
        self.empty_fraction = float((self.count == 0).mean())
        self.terrain = Terrain(_fill(z), left, top, cell)

    def height(self, x, y):
        return self.terrain.height(x, y)

    def gradient(self, x, y):
        return self.terrain.gradient(x, y)


def _fill(z: np.ndarray) -> np.ndarray:
    have = np.isfinite(z)
    if have.all():
        return z
    rr, cc = np.nonzero(have)
    er, ec = np.nonzero(~have)
    out = z.copy()
    out[er, ec] = griddata((rr, cc), z[rr, cc], (er, ec), method="linear")
    still = np.isnan(out)
    if still.any():
        sr, sc = np.nonzero(still)
        out[sr, sc] = griddata((rr, cc), z[rr, cc], (sr, sc), method="nearest")
    return out


# --- Neural height field: interface only (model and loss written by me) ------------------


class NeuralHeightField:
    """Interface for the neural height field. The model and its loss are mine to write.

    Expected use, same as GridMap:
        nf = NeuralHeightField(region)
        nf.fit(points)            # (M, 3) world points from the noisy poses
        nf.height(x, y), nf.gradient(x, y)
    Work in region-local coordinates (x - region.x0, y - region.y0) inside the model;
    float32 cannot hold UTM coordinates to centimetres.
    """

    def __init__(self, region: Region):
        self.region = region

    def fit(self, points: np.ndarray) -> NeuralHeightField:
        raise NotImplementedError("neural height field: model and loss to be written")

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError
