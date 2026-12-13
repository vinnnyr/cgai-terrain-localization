"""Open-ground / play-area boundary for the Midnight Sun Golf Course from DSM - DTM.

Vegetation height (DSM - DTM) separates open ground from trees and buildings, but
mown grass is below lidar resolution, so fairway, rough, greens and paths all read
~0 m. The result is an open-ground boundary clipped to the OSM course outline, not
fairway polygons. See notes.txt, methodology section 5.

Used by scripts/drivable_area.py and notebooks/dtm_explore.py.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_bounds, transform_geom
from scipy import ndimage
from shapely.geometry import Polygon, mapping, shape

RAW = Path("data/raw/midnight_sun")
DERIVED = Path("data/derived/midnight_sun")
_SUFFIX = "10Sept2023_WGS84UTMZone6N_Ellipsoid_Height_25cm.tif"
DTM = RAW / f"Midnight_Sun_Golf_Course_Lidar_Digital_Terrain_Model_{_SUFFIX}"
DSM = RAW / f"Midnight_Sun_Golf_Course_Lidar_Digital_Surface_Model_{_SUFFIX}"
ORTHO = RAW / "Midnight_Sun_Golf_Course_Orthomosaic_10Sept2023_WGS84UTMZone6N_5cm.tif"
COURSE_CACHE = DERIVED / "osm_course.json"
OVERPASS = "https://overpass-api.de/api/interpreter"
COURSE_NAME = "Midnight Sun Golf Course"


@dataclass
class Params:
    max_height: float = 0.3  # DSM-DTM below this is open ground, m
    min_width: float = 8.0  # drop features narrower than this (paths), m
    min_area: float = 1500.0  # drop polygons smaller than this, m^2
    fill_holes: float = 150.0  # fill holes smaller than this (bunkers), m^2
    simplify: float = 0.75  # polygon simplification tolerance, m


@dataclass
class Grid:
    height: np.ndarray  # vegetation height on the working grid, inf where nodata
    transform: Affine
    crs: rasterio.crs.CRS
    bounds_wgs84: tuple[float, float, float, float]

    @property
    def cell(self) -> float:
        return self.transform.a

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) for matplotlib imshow."""
        rows, cols = self.height.shape
        left, top = self.transform * (0, 0)
        right, bottom = self.transform * (cols, rows)
        return left, right, bottom, top


def vegetation_height(cell: float = 1.0, dtm: Path = DTM, dsm: Path = DSM) -> Grid:
    """DSM - DTM, block-max reduced to `cell` metres.

    Block max means any tree, building or nodata pixel inside a cell marks the whole
    cell as not open.
    """
    with rasterio.open(dtm) as t, rasterio.open(dsm) as s:
        assert t.transform == s.transform and t.crs == s.crs, "DTM/DSM grids differ"
        f = max(1, round(cell / t.res[0]))
        rows, cols = t.height // f, t.width // f
        height = (s.read(1, masked=True) - t.read(1, masked=True)).filled(np.inf)
        height = height[: rows * f, : cols * f].reshape(rows, f, cols, f).max(axis=(1, 3))
        return Grid(
            height=height,
            transform=t.transform * Affine.scale(f, f),
            crs=t.crs,
            bounds_wgs84=transform_bounds(t.crs, "EPSG:4326", *t.bounds),
        )


def fetch_course_boundary(grid: Grid, cache: Path = COURSE_CACHE) -> dict:
    """Course outline from OSM (leisure=golf_course), in the grid's CRS. Cached on disk."""
    if not cache.exists():
        w, s, e, n = grid.bounds_wgs84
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
    return transform_geom("EPSG:4326", grid.crs, {"type": "Polygon", "coordinates": [ring]})


def _disk(radius_px: int) -> np.ndarray:
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return x * x + y * y <= radius_px * radius_px


def open_ground_steps(grid: Grid, course: dict, p: Params) -> dict[str, np.ndarray]:
    """Each intermediate mask of the pipeline, in order. The last one is the result."""
    steps = {}
    steps["open"] = grid.height < p.max_height
    course_mask = rasterize([course], out_shape=grid.height.shape, transform=grid.transform)
    steps["in_course"] = steps["open"] & course_mask.astype(bool)
    # Close 1 m specks (single shrubs, lidar dropouts), then open with a disk of
    # diameter min-width so narrow cart paths and tree-line gaps disconnect.
    closed = ndimage.binary_closing(steps["in_course"], structure=_disk(1))
    radius = max(1, round(p.min_width / 2 / grid.cell))
    steps["opened"] = ndimage.binary_opening(closed, structure=_disk(radius))
    # Fill small holes (bunkers, specks) but keep large tree islands as holes.
    mask = steps["opened"]
    holes = ndimage.binary_fill_holes(mask) & ~mask
    lbl, n = ndimage.label(holes)
    sizes = ndimage.sum(holes, lbl, range(1, n + 1)) * grid.cell**2
    steps["filled"] = mask | np.isin(lbl, np.flatnonzero(sizes < p.fill_holes) + 1)
    return steps


def polygonize(mask: np.ndarray, grid: Grid, p: Params) -> list[Polygon]:
    """Mask -> simplified polygons in the grid CRS, largest first, small ones dropped."""
    polys = []
    for geom, _val in shapes(
        mask.astype(np.uint8), mask=mask, transform=grid.transform, connectivity=4
    ):
        poly = shape(geom).simplify(p.simplify, preserve_topology=True)
        if poly.area >= p.min_area:
            polys.append(poly)
    return sorted(polys, key=lambda g: -g.area)


def to_geojson(polys: list[Polygon], grid: Grid) -> dict:
    """WGS84 FeatureCollection, for geojson.io."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": i,
                    "area_m2": round(g.area),
                    "hole": None,
                    "status": "drivable",
                },
                "geometry": transform_geom(grid.crs, "EPSG:4326", mapping(g), precision=7),
            }
            for i, g in enumerate(polys, 1)
        ],
    }
