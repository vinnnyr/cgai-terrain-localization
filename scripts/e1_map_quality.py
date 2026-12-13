"""E1: map quality per study region and mapping density, grid vs. neural height field.

Usage:
    uv run scripts/e1_map_quality.py            (after scripts/simulate_regions.py)
    uv run scripts/e1_map_quality.py --refit    (ignore cached fitted maps)

For each region and mapping spacing (5 m = every mapping position, 10 m = every
2nd in x and y, 20 m = every 4th; the same subsets for every map type): build each
map from those points (noisy poses), evaluate height and slope against the DTM
on the region's fixed 0.25 m grid of open ground, binned by points per cell.
Maps whose fit raises NotImplementedError (the neural field, until written) are
skipped with a note. Maps with cache=True are pickled to data/processed/e1/cache/
after fitting and reloaded on the next run; the cache file name includes a hash of
the map's parameters and its input points, so changing either refits. The neural
field is fitted with torch.manual_seed(0); its parameters go in results.json.

Outputs:
    data/processed/e1/results.json
    figures/e1_spacing.pdf  (primary) error vs. mapping spacing, line per map, panel per region
    figures/e1_density.pdf  (secondary) error vs. points per cell, pooled over spacings;
                            bins with < 100 evaluation points are not drawn
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from terrain_localization.evaluate import (
    DENSITY_LABELS,
    eval_grid,
    evaluate,
    points_per_cell,
    pool,
)
from terrain_localization.maps import REGION_NAMES, GridMap, NeuralHeightField, load_region
from terrain_localization.terrain import Terrain

OUT = Path("data/processed/e1")
CACHE = OUT / "cache"
FIG = Path("figures")
SPACINGS = (5.0, 10.0, 20.0)
COLORS = {"grid": "#257de0", "neural": "#f47230"}  # categorical slots 1, 2
TEXT2 = "#666666"
MIN_BIN = 100  # evaluation points a density bin needs to be plotted


def _fit_neural(d, pts):
    torch.manual_seed(0)
    return NeuralHeightField(d.region).fit(pts)


# name -> (builder(region_data, points), cache the fitted map?)
MAPS = {
    "grid": (lambda d, pts: GridMap(pts, d.region), False),
    "neural": (_fit_neural, True),
}


def map_params(name: str, d) -> dict:
    """The parameters a cached map is fitted with (the neural field's constructor
    defaults); part of the cache key and recorded in results.json."""
    if name != "neural":
        return {}
    nf = NeuralHeightField(d.region)
    return {k: getattr(v, "__name__", v) for k, v in sorted(vars(nf).items()) if k != "region"}


METRICS = [
    ("height_rmse", 100.0, "height RMSE (cm)"),
    ("slope_angle_mae", 1.0, "slope error (deg)"),
]


def build(name, d, pts, spacing, refit):
    builder, cache = MAPS[name]
    # Key: the map's parameters and a fingerprint of its input points, so a changed
    # parameter or changed data (e.g. a different crop) refits.
    data = [len(pts), *np.round(pts.sum(axis=0), 3).tolist()]
    key = hashlib.sha1(json.dumps([map_params(name, d), data]).encode()).hexdigest()[:8]
    path = CACHE / f"{d.name}_{spacing:g}m_{name}_{key}.pkl"
    if cache and path.exists() and not refit:
        return pickle.loads(path.read_bytes()), True
    m = builder(d, pts)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(m))
    return m, False


def _style(axes):
    for ax in np.ravel(axes):
        ax.tick_params(labelsize=7, colors=TEXT2)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)


def _panels(regions, height=3.6):
    return plt.subplots(
        2, len(regions), figsize=(7.0, height), sharex=True, sharey="row", layout="constrained"
    )


def plot_spacing(results: dict, path: Path) -> None:
    regions = list(results)
    fig, axes = _panels(regions)
    for j, reg in enumerate(regions):
        for name in MAPS:
            runs = [results[reg]["spacings"].get(f"{s:g}", {}).get(name) for s in SPACINGS]
            if not any(runs):
                continue
            for i, (key, scale, _) in enumerate(METRICS):
                v = [r["all"][key] * scale if r else np.nan for r in runs]
                axes[i, j].plot(SPACINGS, v, "-o", color=COLORS[name], lw=2, ms=4, label=name)
        axes[0, j].set_title(reg, fontsize=9)
        axes[1, j].set_xlabel("mapping spacing (m)", fontsize=7)
        axes[1, j].set_xticks(SPACINGS)
    for i, (_, _, label) in enumerate(METRICS):
        axes[i, 0].set_ylabel(label, fontsize=8)
    _style(axes)
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=160)


def plot_density(results: dict, path: Path) -> None:
    regions = list(results)
    fig, axes = _panels(regions, height=3.8)
    xs = np.arange(len(DENSITY_LABELS))
    for j, reg in enumerate(regions):
        for name in MAPS:
            runs = [r[name] for r in results[reg]["spacings"].values() if name in r]
            if not runs:
                continue
            pooled = [pool([r["by_density"][b] for r in runs]) for b in xs]
            for i, (key, scale, _) in enumerate(METRICS):
                # Bins with < MIN_BIN points (e.g. ">200": a few steep bank cells) are hidden.
                v = np.array([p[key] * scale if p["n_ok"] >= MIN_BIN else np.nan for p in pooled])
                axes[i, j].plot(xs, v, "-o", color=COLORS[name], lw=2, ms=4, label=name)
        axes[0, j].set_title(reg, fontsize=9)
        axes[1, j].set_xticks(xs, DENSITY_LABELS, rotation=60)
        axes[1, j].set_xlabel("mapping points per 0.25 m cell", fontsize=7)
    for i, (_, _, label) in enumerate(METRICS):
        axes[i, 0].set_ylabel(label, fontsize=8)
    _style(axes)
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--refit", action="store_true", help="ignore cached fitted maps")
    args = ap.parse_args()

    terrain = Terrain.from_geotiff()
    results = {}
    for reg in REGION_NAMES:
        d = load_region(reg)
        grid = eval_grid(terrain, d.region)
        results[reg] = {"n_eval": len(grid.x), "spacings": {}}
        for spacing in SPACINGS:
            pts = d.subset(spacing)
            density = points_per_cell(pts, grid)
            run = results[reg]["spacings"][f"{spacing:g}"] = {}
            for name in MAPS:
                t0 = time.perf_counter()
                try:
                    m, cached = build(name, d, pts, spacing, args.refit)
                except NotImplementedError:
                    print(f"{reg} {spacing:g} m: {name} not implemented yet, skipped")
                    continue
                res = evaluate(m, grid, density)
                res |= {"n_points": len(pts), "seconds": time.perf_counter() - t0}
                res["cached"] = cached
                res["params"] = map_params(name, d)
                run[name] = res
                a = res["all"]
                print(
                    f"{reg:7s} {spacing:4g} m {name:6s} {len(pts) / 1e6:5.2f} M pts  "
                    f"height RMSE {100 * a['height_rmse']:5.2f} cm  "
                    f"slope err {a['slope_angle_mae']:.2f} deg  "
                    f"empty cells {np.mean(density == 0):.1%}"
                )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    FIG.mkdir(exist_ok=True)
    plot_spacing(results, FIG / "e1_spacing")
    plot_density(results, FIG / "e1_density")
    print(f"wrote {OUT / 'results.json'}, {FIG / 'e1_spacing.pdf'}, {FIG / 'e1_density.pdf'}")


if __name__ == "__main__":
    main()
