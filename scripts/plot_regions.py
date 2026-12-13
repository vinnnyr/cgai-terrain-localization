"""Figure: the four study regions on the DTM hillshade, with orthophoto crops.

Usage:
    uv run scripts/plot_regions.py     (after scripts/simulate_regions.py)

Output: figures/study_regions.pdf (and .png)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle
from rasterio.windows import from_bounds

from terrain_localization import open_ground as og

sys.path.insert(0, str(Path(__file__).parent))
from plot_scans import TEXT2, hillshade, load_dtm  # noqa: E402

SUMMARY = Path("data/processed/regions/regions_summary.json")
FIG = Path("figures")
COLORS = {"flat": "#257de0", "bumpy": "#f47230", "green": "#00b894", "sloped": "#6a4ce2"}


def main() -> None:
    regs = {k: v["region"] for k, v in json.loads(SUMMARY.read_text()).items()}
    z, ext = load_dtm()
    hs = hillshade(z, 1.0)
    x0, y0 = ext[0], ext[2]

    fig = plt.figure(figsize=(7.0, 6.0), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.6, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(hs, extent=(0, ext[1] - x0, 0, ext[3] - y0), cmap="gray", vmin=-0.2, vmax=1.1)
    for name, r in regs.items():
        ax.add_patch(
            Rectangle((r["x0"] - x0, r["y0"] - y0), r["size"], r["size"],
                      fill=False, ec=COLORS[name], lw=1.8)
        )  # fmt: skip
        ax.text(r["x0"] - x0, r["y0"] - y0 + r["size"] + 6, name, color=COLORS[name],
                fontsize=8, weight="bold")  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlabel("easting from SW corner (m)", fontsize=8)
    ax.set_ylabel("northing (m)", fontsize=8)
    ax.tick_params(labelsize=7, colors=TEXT2)
    ax.set_title("(a) Study regions, 60 x 60 m", fontsize=9, loc="left")

    with rasterio.open(og.ORTHO) as s:
        for i, (name, r) in enumerate(regs.items()):
            a = fig.add_subplot(gs[1, i])
            w = from_bounds(r["x0"], r["y0"], r["x0"] + r["size"], r["y0"] + r["size"], s.transform)
            img = s.read([1, 2, 3], window=w, out_shape=(3, 360, 360)).astype(float)
            img = np.moveaxis(img, 0, -1)
            lo, hi = np.percentile(img[img < 65535], [2, 98])
            a.imshow(np.clip((img - lo) / (hi - lo), 0, 1))
            for sp in a.spines.values():
                sp.set_edgecolor(COLORS[name])
                sp.set_linewidth(2)
            a.set_xticks([])
            a.set_yticks([])
            slope = np.degrees(np.arctan(r["slope"]))
            a.set_title(
                f"{name}\nrelief {100 * r['relief']:.0f} cm, slope {slope:.1f}°", fontsize=7
            )
    fig.text(0.01, 0.01, "(b) orthophoto of each region", fontsize=8, color=TEXT2)

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "study_regions.pdf", dpi=300)
    fig.savefig(FIG / "study_regions.png", dpi=160)
    print(f"wrote {FIG / 'study_regions.pdf'}")


if __name__ == "__main__":
    main()
