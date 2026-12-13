"""Simulate scan sets in four 60 x 60 m study regions (flat, bumpy, green, sloped).

Usage:
    uv run scripts/simulate_regions.py

Per region (data/processed/regions/, gitignored):
    <region>_mapping.npz       positions on a 5 m grid inside the region (on the
                               sampling mask), 2 headings each, true + noisy poses
    <region>_localization.npz  30 random positions in the region, >= 1.5 m from
                               any mapping position, 1 random heading, true pose only
    regions_summary.json       region bounds and scores, points per region,
                               fraction of region cells with >= 1 mapping point
Array layout as in scripts/simulate_scans.py, plus `region` (name) and
params_json["region"] (bounds and terrain scores).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from terrain_localization.frames import rotation
from terrain_localization.husky import Husky
from terrain_localization.march import march_rays
from terrain_localization.raymarch import SlopeTiles
from terrain_localization.regions import pick_regions
from terrain_localization.simulate import (
    SimParams,
    headings,
    make_set_at,
    region_grid_positions,
    region_random_positions,
    sampling_mask,
)
from terrain_localization.terrain import Terrain

OUT = Path("data/processed/regions")
GRID_SPACING = 5.0  # m, mapping positions
MAP_HEADINGS = 2
N_LOCALIZATION = 30
LOC_MIN_SEP = 1.5  # m from any mapping position


def world_points(s: dict, robot: Husky) -> np.ndarray:
    out = []
    for i, pose in enumerate(s["poses_true"]):
        a, b = s["scan_offsets"][i], s["scan_offsets"][i + 1]
        R = rotation(*pose[3:])
        out.append(pose[:3] + (s["points_sensor"][a:b] + robot.mount) @ R.T)
    return np.concatenate(out)


def coverage(pts: np.ndarray, region, cell: float) -> float:
    """Fraction of the region's `cell`-sized cells holding >= 1 point."""
    k = int(round(region.size / cell))
    inside = region.contains(pts[:, 0], pts[:, 1])
    c = ((pts[inside, 0] - region.x0) / cell).astype(int).clip(0, k - 1)
    r = ((pts[inside, 1] - region.y0) / cell).astype(int).clip(0, k - 1)
    return len(np.unique(r * k + c)) / (k * k)


def main() -> None:
    p = SimParams()
    robot = Husky()
    terrain = Terrain.from_geotiff(max_veg=p.max_veg)
    mask = sampling_mask(terrain, p)
    tiles = SlopeTiles(terrain, tile=p.tile, margin=p.L_margin)
    z_max = float(np.nanmax(terrain.z))

    def cast(origin, dirs, max_range):
        return march_rays(
            terrain.height, origin, dirs, tiles, max_range,
            min_step=p.min_step, max_step=tiles.tile, tol=p.tol, z_max=z_max,
        )  # fmt: skip

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for k, reg in enumerate(pick_regions(terrain, mask)):
        rng = np.random.default_rng(100 + k)
        meta = {"region": asdict(reg)}
        t0 = time.perf_counter()
        xy_map = region_grid_positions(reg, mask, terrain, GRID_SPACING)
        m = make_set_at(
            terrain, xy_map, headings(len(xy_map), MAP_HEADINGS, rng), p, robot, cast, rng,
            noisy=True, extra=meta | {"grid_spacing": GRID_SPACING, "seed": 100 + k},
        )  # fmt: skip
        xy_loc = region_random_positions(
            reg, mask, terrain, N_LOCALIZATION, rng, xy_map, LOC_MIN_SEP
        )
        loc = make_set_at(
            terrain, xy_loc, headings(len(xy_loc), 1, rng), p, robot, cast, rng,
            noisy=False, extra=meta | {"min_sep": LOC_MIN_SEP, "seed": 100 + k},
        )  # fmt: skip
        dt = time.perf_counter() - t0
        for name, s in (("mapping", m), ("localization", loc)):
            s["region"] = np.array(reg.name)
            np.savez_compressed(OUT / f"{reg.name}_{name}.npz", **s)
        pts = world_points(m, robot)
        in_reg = reg.contains(pts[:, 0], pts[:, 1])
        summary[reg.name] = {
            "region": asdict(reg),
            "mapping_positions": len(xy_map),
            "mapping_scans": len(m["poses_true"]),
            "localization_scans": len(loc["poses_true"]),
            "mapping_points": int(len(pts)),
            "mapping_points_inside_region": int(in_reg.sum()),
            "localization_points": int(len(loc["ranges"])),
            "points_per_scan_mapping": float(len(pts) / len(m["poses_true"])),
            "cells_with_mapping_point_0.25m": coverage(pts, reg, 0.25),
            "cells_with_mapping_point_1m": coverage(pts, reg, 1.0),
            "seconds": dt,
        }
        print(reg.name, json.dumps(summary[reg.name] | {"region": None}))
    (OUT / "regions_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
