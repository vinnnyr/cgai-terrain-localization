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
import torch
from scipy.interpolate import griddata
from torch import nn

from terrain_localization.frames import rotation
from terrain_localization.husky import Husky
from terrain_localization.regions import Region
from terrain_localization.terrain import Terrain

REGIONS_DIR = Path("data/processed/regions")
REGION_NAMES = ("flat", "bumpy", "green", "sloped")
# Metres kept around a region: mapping points farther out are dropped at load, and
# the grid extends this far past the region edge.
MAP_MARGIN = 2.0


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


def load_region(name: str, directory: Path = REGIONS_DIR, margin: float = MAP_MARGIN) -> RegionData:
    """Mapping points of a region, built with the noisy poses; points more than
    `margin` metres outside the region are dropped (about 12% of them: long-range
    returns from positions near the edge)."""
    s = dict(np.load(directory / f"{name}_mapping.npz"))
    params = json.loads(str(s["params_json"]))
    robot = Husky(**params["husky"])
    region = Region(**params["region"])
    pts, idx = scan_to_world(s, s["poses_noisy"], robot)
    lo_x, lo_y = region.x0 - margin, region.y0 - margin
    hi_x, hi_y = region.x0 + region.size + margin, region.y0 + region.size + margin
    keep = (pts[:, 0] >= lo_x) & (pts[:, 0] < hi_x) & (pts[:, 1] >= lo_y) & (pts[:, 1] < hi_y)
    pts, idx = pts[keep], idx[keep]
    return RegionData(
        name,
        region,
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

    def __init__(
        self, points: np.ndarray, region: Region, cell: float = 0.25, margin: float = MAP_MARGIN
    ):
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


# --- Neural height field (model and loss written by me) -----------------------------------


# Sine-activation MLP adapted from assignment 2b (SIREN, Sitzmann et al. 2020).


class SineLayer(nn.Module):
    """Linear layer with a sine activation (SIREN).

    First layer: sin(w0 * fc(x)).
    Hidden layers: x + skip_weight * sin(w0 * fc(x)), a residual connection.
    Last layer: plain linear, so the output range is unbounded.

    The first layer is initialised differently from the rest (SIREN paper, Sec. 3.2).
    w0 is the sine frequency (default 30, the paper's); SirenMLP and NeuralHeightField
    use 15, which suits our small networks.
    """

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        is_first=False,
        is_last=False,
        w0=30,
        skip_weight=1,
    ):
        super().__init__()
        self.w0 = w0
        self.is_first = is_first
        self.is_last = is_last
        self.skip_weight = skip_weight
        self.in_features = in_features
        self.out_features = out_features
        self.fc = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        """SIREN initialisation: U(-1/n, 1/n) first layer, U(+-sqrt(6/n)/w0) otherwise."""
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = np.sqrt(6 / self.in_features) / self.w0
            self.fc.weight.uniform_(-bound, bound)

    def forward(self, x):
        if self.is_first:
            return torch.sin(self.w0 * self.fc(x))
        if self.is_last:
            return self.fc(x)
        return x + self.skip_weight * torch.sin(self.w0 * self.fc(x))


class SirenMLP(nn.Module):
    """First sine layer, `hidden_layers` residual sine layers, then a linear output."""

    def __init__(self, in_features, hidden_features, hidden_layers, out_features, w0=15):
        super().__init__()
        self.w0 = w0
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.in_features = in_features
        self.out_features = out_features

        layers = [SineLayer(in_features, hidden_features, is_first=True, w0=w0)]
        for i in range(hidden_layers):
            skip = 1.0 / np.sqrt(i + 1)
            layers.append(SineLayer(hidden_features, hidden_features, w0=w0, skip_weight=skip))
        layers.append(SineLayer(hidden_features, out_features, is_last=True, w0=w0))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class NeuralHeightField:
    """Neural height field: a SIREN fitted to the mapping points by mean squared error
    on standardised heights, trained on random mini-batches.

    Expected use, same as GridMap:
        nf = NeuralHeightField(region)
        nf.fit(points)            # (M, 3) world points from the noisy poses
        nf.height(x, y), nf.gradient(x, y)
    Work in region-local coordinates (x - region.x0, y - region.y0) inside the model;
    float32 cannot hold UTM coordinates to centimetres.
    """

    def __init__(
        self,
        region: Region,
        w0: float = 15.0,
        hidden_features: int = 64,
        hidden_layers: int = 2,
        optimizer=torch.optim.Adam,
        learning_rate=1e-3,
        weight_decay=0.0,
        steps: int = 3000,
        batch_size: int = 8192,
    ):
        self.region = region
        # Sine frequency, passed to SirenMLP in fit. A reported E1 parameter: higher
        # w0 fits finer detail (and sensor noise); the same value means a different
        # spatial frequency on regions of different size.
        self.w0 = w0
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.optimizer_cls = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.steps = steps
        self.batch_size = batch_size

    def _normalize(self, x, y):
        # region-local, then scaled to [-1, 1]
        u = (x - self.region.x0) / self.region.size * 2 - 1
        v = (y - self.region.y0) / self.region.size * 2 - 1
        return torch.tensor(np.stack([u, v], -1), dtype=torch.float32)

    def fit(self, points: np.ndarray) -> NeuralHeightField:
        points = np.asarray(points, dtype=np.float64)
        uv = self._normalize(points[:, 0], points[:, 1])
        # Standardise the target: the last layer starts near zero, heights are ~200 m.
        z = points[:, 2]
        self._z_mean, self._z_std = float(z.mean()), float(z.std()) or 1.0
        z_n = torch.tensor((z - self._z_mean) / self._z_std, dtype=torch.float32)[:, None]

        self.network = SirenMLP(2, self.hidden_features, self.hidden_layers, 1, w0=self.w0)
        opt = self.optimizer_cls(
            self.network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps)
        n = uv.shape[0]
        for _ in range(self.steps):
            idx = torch.randint(0, n, (min(self.batch_size, n),))
            loss = torch.mean((self.network(uv[idx]) - z_n[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        return self

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        with torch.no_grad():
            h_n = self.network(self._normalize(x.ravel(), y.ravel()))[:, 0]
        h = h_n.numpy().astype(np.float64) * self._z_std + self._z_mean
        return h.reshape(x.shape)

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        uv = self._normalize(x.ravel(), y.ravel()).requires_grad_(True)
        (g,) = torch.autograd.grad(self.network(uv).sum(), uv)
        # dh/dx = dh_n/du * du/dx * std, with du/dx = 2 / size (the offset drops out).
        g = g.numpy().astype(np.float64) * self._z_std * 2.0 / self.region.size
        return g[:, 0].reshape(x.shape), g[:, 1].reshape(x.shape)
