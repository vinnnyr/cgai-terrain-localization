"""Write the drivable area (open, lidar-measured ground) for the Midnight Sun Golf Course.

Derived from DSM - DTM, clipped to the OSM course outline. It does not separate
fairway from rough, and does not need to: a mower drives both, and the ground under
the grass is the DTM either way (see terrain_localization.open_ground).

Usage:
    uv run scripts/drivable_area.py
    uv run scripts/drivable_area.py --max-height 0.3 --min-width 8 --min-area 1500

Output: data/derived/midnight_sun/drivable_area.geojson (WGS84, for geojson.io)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields

from terrain_localization.open_ground import (
    DERIVED,
    Params,
    fetch_course_boundary,
    open_ground_steps,
    polygonize,
    to_geojson,
    vegetation_height,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cell", type=float, default=1.0, help="working cell size, m (default 1)")
    for f in fields(Params):
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=float, default=f.default)
    args = ap.parse_args()
    p = Params(**{f.name: getattr(args, f.name) for f in fields(Params)})

    grid = vegetation_height(args.cell)
    print(f"working grid {grid.height.shape[1]}x{grid.height.shape[0]} at {grid.cell:.2f} m")
    steps = open_ground_steps(grid, fetch_course_boundary(grid), p)
    polys = polygonize(steps["filled"], grid, p)

    DERIVED.mkdir(parents=True, exist_ok=True)
    path = DERIVED / "drivable_area.geojson"
    path.write_text(json.dumps(to_geojson(polys, grid)))
    total = sum(g.area for g in polys)
    print(f"wrote {len(polys)} candidate polygons, {total / 1e4:.1f} ha -> {path}")
    for i, g in enumerate(polys, 1):
        print(f"  #{i:<3} {g.area:>9,.0f} m2")


if __name__ == "__main__":
    main()
