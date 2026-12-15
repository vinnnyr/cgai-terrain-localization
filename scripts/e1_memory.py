"""E1 memory: map error vs. storage size, grid vs. neural height field.

Usage:
    uv run scripts/e1_memory.py                 (after scripts/simulate_regions.py)
    uv run scripts/e1_memory.py --spacing 5     (mapping spacing in m; default 10)
    uv run scripts/e1_memory.py --refit         (ignore cached fitted maps)

For each region, at one mapping spacing, fit the grid at several cell sizes and the
neural field at several hidden widths (other parameters at their defaults), and
evaluate each as in e1_map_quality.py.

Memory is what the map must store to answer height queries, counted as float32
values (4 bytes each):
    grid:   one height per cell, over the region plus the margin
            (the per-cell point counts are a diagnostic and not counted);
    neural: the network's weights and biases, plus the two height-standardisation
            constants.

Outputs:
    data/processed/e1/memory.json
    figures/e1_memory.pdf  error vs. memory (log scale), line per map, panel per region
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
from e1_map_quality import CACHE, COLORS, FIG, METRICS, OUT, TEXT2, _style

from terrain_localization.evaluate import eval_grid, evaluate, points_per_cell
from terrain_localization.maps import REGION_NAMES, GridMap, NeuralHeightField, load_region
from terrain_localization.terrain import Terrain

GRID_CELLS = (1.0, 0.5, 0.25, 0.125)  # m
NEURAL_WIDTHS = (16, 32, 64, 128)  # hidden features
BYTES = 4  # float32


def grid_bytes(m: GridMap) -> int:
    return m.terrain.z.size * BYTES


def neural_bytes(m: NeuralHeightField) -> int:
    return (sum(p.numel() for p in m.network.parameters()) + 2) * BYTES


def configs():
    """(map name, setting label, setting value, fit(d, pts), bytes(map), cache?)"""
    for cell in GRID_CELLS:
        yield "grid", "cell (m)", cell, lambda d, pts, c=cell: GridMap(pts, d.region, c), False
    for w in NEURAL_WIDTHS:

        def fit(d, pts, w=w):
            torch.manual_seed(0)
            return NeuralHeightField(d.region, hidden_features=w).fit(pts)

        yield "neural", "width", w, fit, True


def cached_fit(fit, cache, d, pts, tag, refit):
    data = [len(pts), *np.round(pts.sum(axis=0), 3).tolist()]
    if cache:
        params = NeuralHeightField(d.region).__dict__ | {"tag": tag}
        params = {k: getattr(v, "__name__", v) for k, v in params.items() if k != "region"}
        key = hashlib.sha1(json.dumps([sorted(params.items()), data]).encode()).hexdigest()[:8]
        path = CACHE / f"{d.name}_mem_{tag}_{key}.pkl"
        if path.exists() and not refit:
            return pickle.loads(path.read_bytes())
    m = fit(d, pts)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(m))
    return m


def plot(results: dict, spacing: float, path: Path) -> None:
    regions = list(results)
    fig, axes = plt.subplots(
        2, len(regions), figsize=(7.0, 3.8), sharex=True, sharey="row", layout="constrained"
    )
    for j, reg in enumerate(regions):
        for name in COLORS:
            runs = [r for r in results[reg] if r["map"] == name]
            kib = [r["bytes"] / 1024 for r in runs]
            for i, (key, scale, _) in enumerate(METRICS):
                v = [r["all"][key] * scale for r in runs]
                axes[i, j].plot(kib, v, "-o", color=COLORS[name], lw=2, ms=4, label=name)
                if j == 0:  # label each point's setting once, in the first column
                    for x, y, r in zip(kib, v, runs, strict=True):
                        axes[i, j].annotate(
                            f"{r['setting']:g}",
                            (x, y),
                            xytext=(0, 5),
                            textcoords="offset points",
                            ha="center",
                            fontsize=6,
                            color=TEXT2,
                        )
        axes[0, j].set_title(reg, fontsize=9)
        axes[1, j].set_xlabel("memory (KiB, float32)", fontsize=7)
        axes[1, j].set_xscale("log")
    for i, (_, _, label) in enumerate(METRICS):
        axes[i, 0].set_ylabel(label, fontsize=8)
    _style(axes)
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"{spacing:g} m mapping spacing; points labelled by grid cell (m) / network width",
        fontsize=8,
        color=TEXT2,
    )
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--spacing", type=float, default=10.0, help="mapping spacing (m)")
    ap.add_argument("--refit", action="store_true", help="ignore cached fitted maps")
    args = ap.parse_args()

    terrain = Terrain.from_geotiff()
    results = {}
    for reg in REGION_NAMES:
        d = load_region(reg)
        grid = eval_grid(terrain, d.region)
        pts = d.subset(args.spacing)
        density = points_per_cell(pts, grid)
        results[reg] = []
        for name, label, value, fit, cache in configs():
            t0 = time.perf_counter()
            tag = f"{args.spacing:g}m_{name}_{value:g}"
            m = cached_fit(fit, cache, d, pts, tag, args.refit)
            n_bytes = grid_bytes(m) if name == "grid" else neural_bytes(m)
            res = evaluate(m, grid, density)
            res |= {
                "map": name,
                "setting_name": label,
                "setting": value,
                "bytes": n_bytes,
                "seconds": time.perf_counter() - t0,
            }
            results[reg].append(res)
            a = res["all"]
            print(
                f"{reg:7s} {name:6s} {label} {value:<6g} {n_bytes / 1024:8.1f} KiB  "
                f"height RMSE {100 * a['height_rmse']:5.2f} cm  "
                f"slope err {a['slope_angle_mae']:.2f} deg"
            )
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"spacing": args.spacing, "regions": results}
    (OUT / "memory.json").write_text(json.dumps(out, indent=1))
    FIG.mkdir(exist_ok=True)
    plot(results, args.spacing, FIG / "e1_memory")
    print(f"wrote {OUT / 'memory.json'}, {FIG / 'e1_memory.pdf'}")


if __name__ == "__main__":
    main()
