"""Study regions: 60 x 60 m squares inside the sampling mask that differ in terrain.

Scores every candidate window on a 1 m grid:
  coverage  fraction of the window inside the sampling mask (eroded open ground)
  relief    std of the DTM minus its 10 m-Gaussian-smoothed copy (bumpiness at
            ~5-10 m wavelengths; same detrend as notes.txt section 8)
  slope     mean |grad| of the 10 m-smoothed DTM (the broad slope)
and picks, without overlap:
  flat      lowest relief among the gentlest quarter of slopes
  bumpy     highest relief
  sloped    steepest mean slope among windows with below-median relief
  green     centred on an OSM green (golf=green), the one with the best coverage
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from rasterio.warp import transform_geom
from scipy import ndimage
from shapely.geometry import shape

from terrain_localization import open_ground as og
from terrain_localization.terrain import Terrain

GREENS_CACHE = og.DERIVED / "osm_greens.json"


@dataclass
class Region:
    name: str
    x0: float  # west edge (UTM)
    y0: float  # south edge
    size: float
    coverage: float
    relief: float  # m
    slope: float  # m/m

    @property
    def centre(self) -> tuple[float, float]:
        return self.x0 + self.size / 2, self.y0 + self.size / 2

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (
            (x >= self.x0) & (x < self.x0 + self.size) & (y >= self.y0) & (y < self.y0 + self.size)
        )


def fetch_greens(terrain_crs: str = "EPSG:32606", cache: Path = GREENS_CACHE) -> list:
    """OSM golf=green polygons in UTM, from the course's bounding box. Cached on disk."""
    if not cache.exists():
        grid = og.vegetation_height(4.0)
        w, s, e, n = grid.bounds_wgs84
        query = f'[out:json][timeout:60];way["golf"="green"]({s},{w},{n},{e});out geom;'
        for attempt in range(5):
            r = httpx.post(
                og.OVERPASS,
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
    greens = []
    for way in json.loads(cache.read_text())["elements"]:
        ring = [[p["lon"], p["lat"]] for p in way["geometry"]]
        geom = transform_geom("EPSG:4326", terrain_crs, {"type": "Polygon", "coordinates": [ring]})
        greens.append(shape(geom))
    return greens


def score_windows(terrain: Terrain, mask: np.ndarray, size: float = 60.0, cell: float = 1.0):
    """Per-pixel window scores on a `cell` grid; window = size x size centred on the pixel."""
    f = round(cell / terrain.cell)
    rows, cols = (s // f for s in terrain.z.shape)
    z = terrain.z[: rows * f, : cols * f].reshape(rows, f, cols, f)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zc = np.nanmean(z, axis=(1, 3))
    m = mask[: rows * f, : cols * f].reshape(rows, f, cols, f).all(axis=(1, 3))

    def nan_gauss(a, s):
        w = ndimage.gaussian_filter(np.isfinite(a).astype(float), s)
        v = ndimage.gaussian_filter(np.nan_to_num(a), s)
        return v / np.where(w > 0, w, np.nan)

    smooth = nan_gauss(zc, 10.0 / cell)
    resid = np.where(m, zc - smooth, 0.0)
    gy, gx = np.gradient(smooth, cell)
    slope = np.where(m, np.hypot(gx, gy), 0.0)
    k = round(size / cell)
    cov = ndimage.uniform_filter(m.astype(float), k, mode="constant")
    n = np.maximum(cov, 1e-9)
    mean_r = ndimage.uniform_filter(resid, k, mode="constant") / n
    mean_r2 = ndimage.uniform_filter(resid**2, k, mode="constant") / n
    relief = np.sqrt(np.maximum(mean_r2 - mean_r**2, 0))
    mean_slope = ndimage.uniform_filter(slope, k, mode="constant") / n
    return {"coverage": cov, "relief": relief, "slope": mean_slope, "cell": cell, "k": k}


def _region(terrain, sc, name, r, c) -> Region:
    cell, k = sc["cell"], sc["k"]
    cx = terrain.left + (c + 0.5) * cell
    cy = terrain.top - (r + 0.5) * cell
    return Region(
        name, cx - k * cell / 2, cy - k * cell / 2, k * cell,
        float(sc["coverage"][r, c]), float(sc["relief"][r, c]), float(sc["slope"][r, c]),
    )  # fmt: skip


def pick_regions(
    terrain: Terrain, mask: np.ndarray, size: float = 60.0, min_coverage: float = 0.97
) -> list[Region]:
    sc = score_windows(terrain, mask, size)
    ok = sc["coverage"] >= min_coverage
    taken: list[Region] = []

    def free(r, c):
        reg = _region(terrain, sc, "", r, c)
        return all(abs(reg.x0 - t.x0) >= size or abs(reg.y0 - t.y0) >= size for t in taken)

    def best(name, score, valid):
        order = np.argsort(np.where(valid, score, np.inf), axis=None)
        for i in order:
            r, c = np.unravel_index(i, score.shape)
            if not valid[r, c]:
                break
            if free(r, c):
                taken.append(_region(terrain, sc, name, r, c))
                return

    # Green first: OSM greens are few, and the best-covered one may be the only usable one.
    greens = fetch_greens()
    cand = []
    for g in greens:
        cx, cy = g.centroid.x, g.centroid.y
        r = int((terrain.top - cy) / sc["cell"])
        c = int((cx - terrain.left) / sc["cell"])
        cand.append((sc["coverage"][r, c], r, c))
    cov, r, c = max(cand)
    taken.append(_region(terrain, sc, "green", r, c))

    best("bumpy", -sc["relief"], ok)
    gentle = ok & (sc["slope"] <= np.percentile(sc["slope"][ok], 25))
    best("flat", sc["relief"], gentle)
    sloped_ok = ok & (sc["relief"] <= np.median(sc["relief"][ok]))
    best("sloped", -sc["slope"], sloped_ok)
    return taken
