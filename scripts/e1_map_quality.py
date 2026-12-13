"""E1: map quality per study region, grid baseline vs. neural height field.

Usage:
    uv run scripts/e1_map_quality.py            (after scripts/simulate_regions.py)

For each region: mapping points from the noisy poses -> each map -> height and
slope error against the DTM, binned by distance to the nearest mapping position.
Maps whose fit raises NotImplementedError (the neural field, until written) are
skipped with a note.

Outputs:
    data/processed/e1/results.json
    figures/e1_map_error.pdf (and .png): error vs. distance, one line per map,
    one column per region (top: height RMSE, bottom: slope-angle error)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from terrain_localization.evaluate import eval_grid, evaluate
from terrain_localization.maps import REGION_NAMES, GridMap, NeuralHeightField, load_region
from terrain_localization.terrain import Terrain

OUT = Path("data/processed/e1")
FIG = Path("figures")
COLORS = {"grid": "#257de0", "neural": "#f47230"}  # categorical slots 1, 2
TEXT2 = "#666666"

MAPS = {
    "grid": lambda d: GridMap(d.points, d.region),
    "neural": lambda d: NeuralHeightField(d.region).fit(d.points),
}


def plot(results: dict, path: Path) -> None:
    regions = list(results)
    fig, axes = plt.subplots(
        2, len(regions), figsize=(7.0, 3.6), sharex=True, sharey="row", layout="constrained"
    )
    for j, reg in enumerate(regions):
        for name, res in results[reg]["maps"].items():
            e = np.asarray(res["edges"])
            mid = 0.5 * (e[:-1] + e[1:])
            for i, (key, scale) in enumerate([("height_rmse", 100.0), ("slope_angle_mae", 1.0)]):
                v = np.array([b.get(key, np.nan) * scale for b in res["by_distance"]])
                axes[i, j].plot(mid, v, "-o", color=COLORS[name], lw=2, ms=4, label=name)
        axes[0, j].set_title(reg, fontsize=9)
        axes[1, j].set_xlabel("distance to nearest\nmapping position (m)", fontsize=7)
    axes[0, 0].set_ylabel("height RMSE (cm)", fontsize=8)
    axes[1, 0].set_ylabel("slope error (deg)", fontsize=8)
    for ax in axes.ravel():
        ax.tick_params(labelsize=7, colors=TEXT2)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, -1].legend(fontsize=7, frameon=False)
    FIG.mkdir(exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=160)


def main() -> None:
    terrain = Terrain.from_geotiff()
    results = {}
    for reg in REGION_NAMES:
        d = load_region(reg)
        grid = eval_grid(terrain, d.region, d.positions)
        results[reg] = {"n_points": len(d.points), "n_eval": len(grid.x), "maps": {}}
        for name, build in MAPS.items():
            t0 = time.perf_counter()
            try:
                m = build(d)
            except NotImplementedError:
                print(f"{reg}: {name} map not implemented yet, skipped")
                continue
            res = evaluate(m, grid)
            res["build_seconds"] = time.perf_counter() - t0
            if isinstance(m, GridMap):
                res["empty_cell_fraction"] = m.empty_fraction
            results[reg]["maps"][name] = res
            a = res["all"]
            print(
                f"{reg:7s} {name:6s} height RMSE {100 * a['height_rmse']:.2f} cm, "
                f"bias {100 * a['height_bias']:+.2f} cm, slope error {a['slope_angle_mae']:.2f} deg"
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    plot(results, FIG / "e1_map_error")
    print(f"wrote {OUT / 'results.json'} and {FIG / 'e1_map_error.pdf'}")


if __name__ == "__main__":
    main()
