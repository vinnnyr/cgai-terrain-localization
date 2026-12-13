"""Simulated LiDAR scan sets: pose sampling, noise, and scan generation.

A *set* is n_positions robot positions x n_headings yaws. Each scan stores its
TRUE body pose; the mapping set also stores a NOISY pose (true + Gaussian noise),
which map building uses later. Points are always generated from the true pose.

Ray status codes (per beam x azimuth):
  HIT      kept: hit open ground
  MISS     no ground within max range
  INVALID  the ray reached unknown terrain (nodata) first
  DROPPED  hit, but outside open ground (DSM - DTM >= max_veg): trees, buildings;
           the DTM there is bare earth a real sensor would not see
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from terrain_localization import open_ground as og
from terrain_localization.frames import sensor_rays
from terrain_localization.husky import Husky, rest_on_terrain
from terrain_localization.raymarch import HIT, INVALID, MISS
from terrain_localization.sensor import PRESETS, LidarSpec
from terrain_localization.terrain import Terrain

DROPPED = 3

# cast(origin (3,), dirs (N, 3), max_range) -> (t (N,), status (N,))
CastFn = Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]]


@dataclass
class SimParams:
    sensor: str = "OS1-32"
    n_positions_mapping: int = 30
    n_positions_localization: int = 30
    n_headings: int = 8  # evenly spaced, plus one random offset per position
    margin: float = 2.0  # erode the sampling mask by this much, m
    max_veg: float = 0.3  # open ground: DSM - DTM below this, m
    min_separation: float = 2.0  # localization positions this far from mapping ones, m
    sigma_xyz: float = 0.02  # mapping pose noise per axis, m
    sigma_rot_deg: float = 0.1  # mapping pose noise on roll, pitch, yaw, deg
    seed_mapping: int = 1
    seed_localization: int = 2
    tile: float = 8.0  # slope-bound tile size, m
    L_margin: float = 1.1  # safety factor on the per-tile slope bound
    min_step: float = 0.01  # m
    tol: float = 1e-3  # bisection tolerance, m

    @property
    def spec(self) -> LidarSpec:
        return PRESETS[self.sensor]


def sampling_mask(terrain: Terrain, p: SimParams) -> np.ndarray:
    """Drivable area (notes.txt section 5) AND open ground, eroded by p.margin."""
    grid = og.vegetation_height(1.0)
    drivable = og.open_ground_steps(grid, og.fetch_course_boundary(grid), og.Params())["filled"]
    f = round(grid.cell / terrain.cell)
    up = np.zeros_like(terrain.open_mask)
    big = np.repeat(np.repeat(drivable, f, axis=0), f, axis=1)
    up[: big.shape[0], : big.shape[1]] = big
    mask = up & terrain.open_mask
    r = max(1, round(p.margin / terrain.cell))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return ndimage.binary_erosion(mask, structure=xx * xx + yy * yy <= r * r)


def sample_positions(
    terrain: Terrain,
    mask: np.ndarray,
    n: int,
    rng: np.random.Generator,
    avoid: np.ndarray | None = None,
    min_sep: float = 0.0,
) -> np.ndarray:
    """(n, 2) world positions, uniform over `mask`, at least min_sep from `avoid`."""
    rows, cols = np.nonzero(mask)
    tree = cKDTree(avoid) if avoid is not None and len(avoid) else None
    out = np.empty((0, 2))
    while len(out) < n:
        k = rng.integers(0, len(rows), 2 * n)
        jitter = rng.uniform(-0.5, 0.5, (2, len(k)))  # anywhere inside the cell
        x, y = terrain.cell_centre(rows[k] + jitter[0], cols[k] + jitter[1])
        xy = np.column_stack([x, y])
        if tree is not None:
            xy = xy[tree.query(xy)[0] >= min_sep]
        out = np.vstack([out, xy])
    return out[:n]


def headings(n_positions: int, n_headings: int, rng: np.random.Generator) -> np.ndarray:
    """(n_positions, n_headings) yaws: evenly spaced plus a random offset per position."""
    offset = rng.uniform(0, 2 * np.pi / n_headings, (n_positions, 1))
    return (offset + 2 * np.pi * np.arange(n_headings) / n_headings) % (2 * np.pi)


def add_pose_noise(poses: np.ndarray, p: SimParams, rng: np.random.Generator) -> np.ndarray:
    noise = np.concatenate(
        [
            rng.normal(0, p.sigma_xyz, (len(poses), 3)),
            rng.normal(0, np.radians(p.sigma_rot_deg), (len(poses), 3)),
        ],
        axis=1,
    )
    return poses + noise


def simulate_scans(
    terrain: Terrain,
    poses: np.ndarray,
    spec: LidarSpec,
    robot: Husky,
    cast: CastFn,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Scan every pose. Returns ragged point arrays (concatenated, with offsets)
    and the full per-ray status grid."""
    n_az = spec.n_azimuth
    # Random spin phase per scan (uniform within one azimuth step): headings 45 deg
    # apart are a whole number of steps, so without it the 8 scans at a position
    # would fire the same world rays.
    phases = rng.uniform(0, 2 * np.pi / n_az, len(poses))
    status = np.empty((len(poses), spec.n_beams, n_az), np.uint8)
    pts, rng_m, rng_true, beam, az, offsets = [], [], [], [], [], [0]
    for i, pose in enumerate(poses):
        dirs = spec.directions(phases[i]).reshape(-1, 3)
        origin, d = sensor_rays(pose, robot.mount, dirs)
        t, st = cast(origin, d, spec.max_range)
        hit = st == HIT
        hp = origin + t[hit, None] * d[hit]
        r, c = (
            np.floor((terrain.top - hp[:, 1]) / terrain.cell),
            np.floor((hp[:, 0] - terrain.left) / terrain.cell),
        )
        open_ = terrain.open_mask[r.astype(int), c.astype(int)]
        st = st.copy()
        idx = np.flatnonzero(hit)
        st[idx[~open_]] = DROPPED
        keep = st == HIT
        t_true = t[keep]
        t_meas = t_true + rng.normal(0, spec.range_sigma, len(t_true))
        pts.append((t_meas[:, None] * dirs[keep]).astype(np.float32))
        rng_m.append(t_meas.astype(np.float32))
        rng_true.append(t_true.astype(np.float32))
        k = np.flatnonzero(keep)
        beam.append((k // n_az).astype(np.uint8))
        az.append((k % n_az).astype(np.uint16))
        offsets.append(offsets[-1] + len(k))
        status[i] = st.reshape(spec.n_beams, n_az)
    return {
        "points_sensor": np.concatenate(pts),
        "ranges": np.concatenate(rng_m),
        "ranges_true": np.concatenate(rng_true),
        "beam_index": np.concatenate(beam),
        "azimuth_index": np.concatenate(az),
        "scan_offsets": np.asarray(offsets, np.int64),
        "status": status,
        "hit_mask": status == HIT,
        "azimuth_phase": phases,
    }


def make_set_at(
    terrain: Terrain,
    xy: np.ndarray,
    yaw: np.ndarray,
    p: SimParams,
    robot: Husky,
    cast: CastFn,
    rng: np.random.Generator,
    noisy: bool,
    extra: dict | None = None,
) -> dict[str, np.ndarray]:
    """Scan set for given positions xy (n, 2) and yaws (n, n_headings)."""
    n, n_head = yaw.shape
    pos_idx = np.repeat(np.arange(n), n_head)
    poses = rest_on_terrain(terrain.height, xy[pos_idx, 0], xy[pos_idx, 1], yaw.ravel(), robot)
    out = {"positions": xy, "position_index": pos_idx, "poses_true": poses}
    if noisy:
        out["poses_noisy"] = add_pose_noise(poses, p, rng)
    out |= simulate_scans(terrain, poses, p.spec, robot, cast, rng)
    meta = {"sim": asdict(p), "husky": asdict(robot)} | (extra or {})
    out["params_json"] = np.array(json.dumps(meta))
    el, az = p.spec.angles()
    out["beam_elevation"], out["azimuth"] = el, az  # add azimuth_phase[scan] to azimuth
    return out


def make_set(
    terrain: Terrain,
    mask: np.ndarray,
    p: SimParams,
    robot: Husky,
    cast: CastFn,
    seed: int,
    n_positions: int,
    noisy: bool,
    avoid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Course-wide set: uniform positions over `mask`, p.n_headings per position."""
    rng = np.random.default_rng(seed)
    xy = sample_positions(terrain, mask, n_positions, rng, avoid, p.min_separation)
    yaw = headings(n_positions, p.n_headings, rng)
    return make_set_at(terrain, xy, yaw, p, robot, cast, rng, noisy, {"seed": seed})


def region_grid_positions(region, mask: np.ndarray, terrain: Terrain, spacing: float):
    """Positions on a `spacing` grid inside the region (cell-centred), kept if on `mask`."""
    g = np.arange(spacing / 2, region.size, spacing)
    gx, gy = np.meshgrid(region.x0 + g, region.y0 + g)
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    r = np.floor((terrain.top - xy[:, 1]) / terrain.cell).astype(int)
    c = np.floor((xy[:, 0] - terrain.left) / terrain.cell).astype(int)
    return xy[mask[r, c]]


def region_random_positions(region, mask, terrain, n, rng, avoid, min_sep):
    """n uniform positions inside the region on `mask`, >= min_sep from `avoid`."""
    sub = np.zeros_like(mask)
    r0 = int((terrain.top - (region.y0 + region.size)) / terrain.cell)
    c0 = int((region.x0 - terrain.left) / terrain.cell)
    k = int(round(region.size / terrain.cell))
    sub[r0 : r0 + k, c0 : c0 + k] = mask[r0 : r0 + k, c0 : c0 + k]
    xy = sample_positions(terrain, sub, n, rng, avoid, min_sep)
    return xy[region.contains(xy[:, 0], xy[:, 1])][:n]


STATUS_NAMES = {HIT: "hit", MISS: "miss", INVALID: "invalid", DROPPED: "dropped"}
