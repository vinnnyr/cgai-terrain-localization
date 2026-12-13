"""Figure: sampled poses on the DTM, one scan coloured by range, hits vs range.

Usage:
    uv run scripts/plot_scans.py          (after scripts/simulate_scans.py)

Output: figures/lidar_scans.pdf (and .png for a quick look)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from rasterio.enums import Resampling

from terrain_localization import open_ground as og
from terrain_localization.frames import rotation
from terrain_localization.husky import Husky

DATA = Path("data/processed")
FIG = Path("figures")
MAPPING, LOCALIZATION = "#257de0", "#f47230"  # categorical slots 1, 2
TEXT2 = "#666666"
RANGE_CMAP = LinearSegmentedColormap.from_list(  # sequential blue, steps 250 -> 700
    "range", ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
)


def hillshade(z: np.ndarray, cell: float, az=315.0, alt=35.0, exag=3.0) -> np.ndarray:
    gy, gx = np.gradient(z * exag, cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, e = np.radians(az), np.radians(alt)
    return np.sin(e) * np.cos(slope) + np.cos(e) * np.sin(slope) * np.cos(a - aspect)


def load_dtm(cell: float = 1.0):
    with rasterio.open(og.DTM) as s:
        f = round(cell / s.res[0])
        z = s.read(
            1, masked=True, out_shape=(s.height // f, s.width // f), resampling=Resampling.average
        )
        b = s.bounds
    z = np.where(z.mask, np.nan, z.data)
    return z, (b.left, b.right, b.bottom, b.top)


def arrows(ax, poses, color, length, label):
    x, y, yaw = poses[:, 0], poses[:, 1], poses[:, 5]
    ax.quiver(
        x, y, np.cos(yaw), np.sin(yaw), color=color, angles="xy", scale_units="xy",
        scale=1 / length, width=0.0025, headwidth=3.5, headlength=4, label=label,
    )  # fmt: skip


def main() -> None:
    m = dict(np.load(DATA / "scans_mapping.npz"))
    loc = dict(np.load(DATA / "scans_localization.npz"))
    z, ext = load_dtm()
    hs = hillshade(z, 1.0)
    x0, y0 = ext[0], ext[2]  # plot in metres from the SW corner

    fig = plt.figure(figsize=(7.0, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], width_ratios=[1, 1])
    ax_site = fig.add_subplot(gs[0, :])
    ax_scan = fig.add_subplot(gs[1, 0])
    ax_hist = fig.add_subplot(gs[1, 1])

    # (a) site with poses
    local = (ext[0] - x0, ext[1] - x0, ext[2] - y0, ext[3] - y0)
    ax_site.imshow(hs, extent=local, cmap="gray", vmin=-0.2, vmax=1.1, interpolation="none")
    for s, color, label in [(m, MAPPING, "mapping"), (loc, LOCALIZATION, "localization")]:
        p = s["poses_true"].copy()
        p[:, 0] -= x0
        p[:, 1] -= y0
        arrows(ax_site, p, color, 9.0, f"{label} ({len(s['positions'])} positions x 8 headings)")
    ax_site.set_aspect("equal")
    ax_site.set_xlabel("easting from SW corner (m)")
    ax_site.set_ylabel("northing (m)")
    ax_site.legend(loc="lower left", fontsize=7, frameon=True)
    ax_site.set_title("(a) Sampled robot poses on the DTM hillshade", fontsize=9, loc="left")

    # (b) one mapping scan in the world frame, coloured by range
    i = 0
    a, b = m["scan_offsets"][i], m["scan_offsets"][i + 1]
    pose = m["poses_true"][i]
    R = rotation(*pose[3:])
    pts = pose[:3] + (m["points_sensor"][a:b] + Husky().mount) @ R.T
    r = m["ranges"][a:b]
    half = 45.0
    cx, cy = pose[0] - x0, pose[1] - y0
    # Faint background so the points carry the panel.
    ax_scan.imshow(hs, extent=local, cmap="gray", vmin=-0.2, vmax=1.1, alpha=0.35)
    sc = ax_scan.scatter(
        pts[:, 0] - x0, pts[:, 1] - y0, c=r, s=0.8, cmap=RANGE_CMAP, vmin=0, vmax=40,
        linewidths=0, rasterized=True,
    )  # fmt: skip
    arrows(ax_scan, np.array([[cx, cy, 0, 0, 0, pose[5]]]), MAPPING, 6.0, None)
    ax_scan.set_xlim(cx - half, cx + half)
    ax_scan.set_ylim(cy - half, cy + half)
    ax_scan.set_aspect("equal")
    ax_scan.set_xlabel("easting (m)")
    ax_scan.set_ylabel("northing (m)")
    ax_scan.set_title(f"(b) One scan, {b - a:,} points", fontsize=9, loc="left")
    cb = fig.colorbar(sc, ax=ax_scan, shrink=0.8, pad=0.02)
    cb.set_label("range (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    cb.outline.set_visible(False)

    # (c) kept ground hits per scan vs range
    edges = np.arange(0, 95, 5)
    w = 2.0
    for k, (s, color, label) in enumerate(
        [(m, MAPPING, "mapping"), (loc, LOCALIZATION, "localization")]
    ):
        n_scans = len(s["scan_offsets"]) - 1
        h = np.histogram(s["ranges_true"], edges)[0] / n_scans
        ax_hist.bar(edges[:-1] + 0.5 + k * w, h, width=w, color=color, label=label, align="edge")
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("range (m)")
    ax_hist.set_ylabel("ground hits per scan (5 m bins)")
    ax_hist.set_title("(c) Ground hits fall off with range", fontsize=9, loc="left")
    ax_hist.legend(fontsize=7, frameon=False)
    for ax in (ax_site, ax_scan, ax_hist):
        ax.tick_params(labelsize=7, colors=TEXT2)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax_hist.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax_hist.set_axisbelow(True)

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "lidar_scans.pdf", dpi=300)
    fig.savefig(FIG / "lidar_scans.png", dpi=160)
    print(f"wrote {FIG / 'lidar_scans.pdf'}")


if __name__ == "__main__":
    main()
