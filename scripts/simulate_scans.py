"""Simulate the mapping and localization LiDAR scan sets on the Midnight Sun DTM.

Usage:
    uv run scripts/simulate_scans.py
    uv run scripts/simulate_scans.py --n-positions-mapping 30 --n-positions-localization 30

Outputs (data/processed/, gitignored):
    scans_mapping.npz       true and noisy poses
    scans_localization.npz  true poses only
    scans_summary.json      points per scan, rays/s, status fractions, hits vs range

Each .npz holds: points_sensor (M, 3) float32 in the sensor frame, ranges (M,)
(with range noise) and ranges_true, beam_index, azimuth_index, scan_offsets
(n_scans + 1; scan i is rows offsets[i]:offsets[i+1]), status and hit_mask
(n_scans, n_beams, n_azimuth), poses_true (n_scans, 6) = body x, y, z, roll,
pitch, yaw (rad), poses_noisy (mapping only), positions, position_index,
beam_elevation, azimuth (rad; scan i's beams are at azimuth + azimuth_phase[i]),
azimuth_phase (n_scans,), and params_json (every parameter).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from terrain_localization.husky import Husky
from terrain_localization.march import march_rays
from terrain_localization.raymarch import SlopeTiles
from terrain_localization.simulate import STATUS_NAMES, SimParams, make_set, sampling_mask
from terrain_localization.terrain import Terrain

OUT = Path("data/processed")


def summarize(s: dict, seconds: float) -> dict:
    st = s["status"]
    n_rays = st.size
    pts = np.diff(s["scan_offsets"])
    edges = np.arange(0, 100, 10)
    hist = np.histogram(s["ranges_true"], edges)[0] / len(pts)
    hits = st == 0
    dropped = st == 3
    return {
        "n_scans": len(pts),
        "points_per_scan": {
            "mean": float(pts.mean()),
            "min": int(pts.min()),
            "max": int(pts.max()),
        },
        "rays_per_second": n_rays / seconds,
        "status_fraction": {name: float((st == k).mean()) for k, name in STATUS_NAMES.items()},
        "dropped_fraction_of_ground_hits": float(dropped.sum() / (hits.sum() + dropped.sum())),
        "kept_hits_per_scan_by_range_m": {
            f"{a}-{b}": float(h) for a, b, h in zip(edges[:-1], edges[1:], hist, strict=True)
        },
        "kept_hit_fraction_by_beam": [float(v) for v in hits.mean(axis=(0, 2))],
        "max_kept_range_by_beam_p95": [
            float(np.percentile(s["ranges_true"][s["beam_index"] == b], 95))
            if (s["beam_index"] == b).any()
            else None
            for b in range(st.shape[1])
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for f in fields(SimParams):
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = ap.parse_args()
    p = SimParams(**{f.name: getattr(args, f.name) for f in fields(SimParams)})
    robot = Husky()

    terrain = Terrain.from_geotiff(max_veg=p.max_veg)
    mask = sampling_mask(terrain, p)
    tiles = SlopeTiles(terrain, tile=p.tile, margin=p.L_margin)
    z_max = float(np.nanmax(terrain.z))
    print(f"sampling area {mask.sum() * terrain.cell**2 / 1e4:.1f} ha, L {tiles.global_max:.2f}")

    def cast(origin, dirs, max_range):
        return march_rays(
            terrain.height, origin, dirs, tiles, max_range,
            min_step=p.min_step, max_step=tiles.tile, tol=p.tol, z_max=z_max,
        )  # fmt: skip

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    mapping_xy = None
    for name, seed, n, noisy in [
        ("mapping", p.seed_mapping, p.n_positions_mapping, True),
        ("localization", p.seed_localization, p.n_positions_localization, False),
    ]:
        t0 = time.perf_counter()
        s = make_set(terrain, mask, p, robot, cast, seed, n, noisy, avoid=mapping_xy)
        dt = time.perf_counter() - t0
        if name == "mapping":
            mapping_xy = s["positions"]
        np.savez_compressed(OUT / f"scans_{name}.npz", **s)
        summary[name] = summarize(s, dt)
        print(f"{name}: {summary[name]['n_scans']} scans in {dt:.0f} s")
        print(json.dumps(summary[name], indent=1)[:1500])
    (OUT / "scans_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
