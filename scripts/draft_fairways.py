"""Draft fairway polygons for the Midnight Sun Golf Course from DSM - DTM.

Vegetation height (DSM - DTM) separates open ground from trees and buildings, but
mown grass is below lidar resolution, so fairway, rough, greens and paths all read
~0 m. The output is therefore *open-ground candidates* clipped to the OSM course
boundary: review and edit them in geojson.io before treating them as fairways.

Usage:
    uv run scripts/draft_fairways.py
    uv run scripts/draft_fairways.py --max-height 0.3 --min-width 8 --min-area 1500

Output: data/derived/midnight_sun/fairways_draft.geojson (WGS84, for geojson.io)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_bounds, transform_geom
from scipy import ndimage
from shapely.geometry import mapping, shape

RAW = Path("data/raw/midnight_sun")
OUT = Path("data/derived/midnight_sun")
_SUFFIX = "10Sept2023_WGS84UTMZone6N_Ellipsoid_Height_25cm.tif"
DTM = RAW / f"Midnight_Sun_Golf_Course_Lidar_Digital_Terrain_Model_{_SUFFIX}"
DSM = RAW / f"Midnight_Sun_Golf_Course_Lidar_Digital_Surface_Model_{_SUFFIX}"
OVERPASS = "https://overpass-api.de/api/interpreter"
COURSE_NAME = "Midnight Sun Golf Course"


def fetch_course_boundary(bounds_wgs84, crs, cache: Path) -> dict:
    """Course outline from OSM (leisure=golf_course), reprojected to `crs`. Cached."""
    if not cache.exists():
        s, w, n, e = bounds_wgs84[1], bounds_wgs84[0], bounds_wgs84[3], bounds_wgs84[2]
        query = (
            f'[out:json][timeout:60];way["leisure"="golf_course"]["name"="{COURSE_NAME}"]'
            f"({s},{w},{n},{e});out geom;"
        )
        # The public Overpass server is often at capacity; back off and retry.
        for attempt in range(5):
            r = httpx.post(
                OVERPASS,
                data={"data": query},
                timeout=120,
                headers={"User-Agent": "terrain-data-script/0.1"},
            )
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                break
            time.sleep(5 * 2**attempt)
        else:
            raise RuntimeError(f"Overpass failed: {r.status_code} {r.text[:200]}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(r.text)
    (way,) = json.loads(cache.read_text())["elements"]
    ring = [[p["lon"], p["lat"]] for p in way["geometry"]]
    return transform_geom("EPSG:4326", crs, {"type": "Polygon", "coordinates": [ring]})


def disk(radius_px: int) -> np.ndarray:
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return x * x + y * y <= radius_px * radius_px


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cell", type=float, default=1.0, help="working cell size, m (default 1)")
    ap.add_argument(
        "--max-height", type=float, default=0.3, help="DSM-DTM below this is open ground, m"
    )
    ap.add_argument(
        "--min-width", type=float, default=8.0, help="drop features narrower than this (paths), m"
    )
    ap.add_argument(
        "--min-area", type=float, default=1500.0, help="drop polygons smaller than this, m^2"
    )
    ap.add_argument(
        "--fill-holes",
        type=float,
        default=150.0,
        help="fill holes smaller than this (bunkers), m^2",
    )
    ap.add_argument(
        "--simplify", type=float, default=0.75, help="polygon simplification tolerance, m"
    )
    args = ap.parse_args()

    with rasterio.open(DTM) as dtm, rasterio.open(DSM) as dsm:
        assert dtm.transform == dsm.transform and dtm.crs == dsm.crs, "DTM/DSM grids differ"
        f = max(1, round(args.cell / dtm.res[0]))
        out_shape = (dtm.height // f, dtm.width // f)
        h, w = out_shape[0] * f, out_shape[1] * f
        # Vegetation height at native res; nodata counts as "not open".
        height = (dsm.read(1, masked=True) - dtm.read(1, masked=True)).filled(np.inf)[:h, :w]
        transform = dtm.transform * dtm.transform.scale(f, f)
        crs = dtm.crs
        bounds_wgs84 = transform_bounds(crs, "EPSG:4326", *dtm.bounds)
    cell = transform.a
    print(f"working grid {out_shape[1]}x{out_shape[0]} at {cell:.2f} m")

    # Block max, so any tree/building/nodata pixel inside a cell marks it as not open.
    height = height.reshape(out_shape[0], f, out_shape[1], f).max(axis=(1, 3))
    open_ground = height < args.max_height

    course = fetch_course_boundary(bounds_wgs84, crs, OUT / "osm_course.json")
    open_ground &= rasterize([course], out_shape=out_shape, transform=transform).astype(bool)

    # Close 1 m specks (single shrubs, lidar dropouts), then open with a disk of
    # diameter min-width so narrow cart paths and tree-line gaps disconnect.
    mask = ndimage.binary_closing(open_ground, structure=disk(1))
    mask = ndimage.binary_opening(mask, structure=disk(max(1, round(args.min_width / 2 / cell))))

    # Fill small holes (bunkers, specks) but keep large tree islands as holes.
    holes = ndimage.binary_fill_holes(mask) & ~mask
    lbl, n = ndimage.label(holes)
    sizes = ndimage.sum(holes, lbl, range(1, n + 1)) * cell * cell
    mask |= np.isin(lbl, np.flatnonzero(sizes < args.fill_holes) + 1)

    features = []
    for geom, _val in shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=4):
        poly = shape(geom).simplify(args.simplify, preserve_topology=True)
        if poly.area < args.min_area:
            continue
        features.append((poly.area, poly))
    features.sort(key=lambda t: -t[0])

    fc = {"type": "FeatureCollection", "features": []}
    for i, (area, poly) in enumerate(features, 1):
        fc["features"].append(
            {
                "type": "Feature",
                "properties": {"id": i, "area_m2": round(area), "hole": None, "status": "draft"},
                "geometry": transform_geom(crs, "EPSG:4326", mapping(poly), precision=7),
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fairways_draft.geojson"
    path.write_text(json.dumps(fc))
    total = sum(a for a, _ in features)
    print(f"wrote {len(features)} candidate polygons, {total / 1e4:.1f} ha -> {path}")
    for i, (area, _) in enumerate(features, 1):
        print(f"  #{i:<3} {area:>9,.0f} m2")


if __name__ == "__main__":
    main()
