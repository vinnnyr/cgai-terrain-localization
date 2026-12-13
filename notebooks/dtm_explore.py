import marimo

app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio
    from matplotlib.colors import LightSource
    from rasterio.windows import from_bounds

    DTM = Path("data/raw/midnight_sun") / (
        "Midnight_Sun_Golf_Course_Lidar_Digital_Terrain_Model_10Sept2023_"
        "WGS84UTMZone6N_Ellipsoid_Height_25cm.tif"
    )
    with rasterio.open(DTM) as _src:
        full = _src.bounds
    return DTM, LightSource, from_bounds, full, mo, np, plt, rasterio


@app.cell
def _(full, mo):
    # Ranges are in metres relative to the SW corner of the DTM, so they're easy to read.
    w, h = int(full.right - full.left), int(full.top - full.bottom)
    x = mo.ui.range_slider(0, w, value=[0, w], step=5, label="East (m)", full_width=True)
    y = mo.ui.range_slider(0, h, value=[0, h], step=5, label="North (m)", full_width=True)
    mo.vstack(
        [
            x,
            y,
            mo.md("Narrow both ranges to zoom; the window is re-read at full 0.25 m resolution."),
        ]
    )
    return x, y


@app.cell
def _(DTM, from_bounds, full, np, rasterio, x, y):
    left, right = full.left + x.value[0], full.left + x.value[1]
    bottom, top = full.bottom + y.value[0], full.bottom + y.value[1]
    with rasterio.open(DTM) as src:
        win = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
        # Cap at ~1600 px on the long side; full res kicks in once the window is <= 400 m
        step = max(1, int(max(win.width, win.height) // 1600) + 1)
        z = src.read(
            1,
            window=win,
            masked=True,
            out_shape=(max(1, int(win.height) // step), max(1, int(win.width) // step)),
        )
        res = src.res[0] * step
        wb = src.window_bounds(win)
    # Swap the float32-min nodata fill for NaN so colormapping doesn't overflow
    z = np.ma.masked_invalid(np.where(z.mask, np.nan, z.data))
    extent = (wb[0], wb[2], wb[1], wb[3])
    return extent, res, z


@app.cell
def _(LightSource, extent, mo, plt, res, z):
    ls = LightSource(azdeg=315, altdeg=35)
    shade = ls.hillshade(z.filled(z.min()), vert_exag=3, dx=res, dy=res)

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 6), constrained_layout=True, sharex=True, sharey=True
    )
    im = axes[0].imshow(z, extent=extent, cmap="viridis")
    axes[0].set_title("DTM elevation (ellipsoid height)")
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="m (assumed)")
    axes[1].imshow(shade, extent=extent, cmap="gray")
    axes[1].set_title("Hillshade (3x vertical exaggeration)")
    for ax in axes:
        ax.set_xlabel("Easting (UTM 6N)")
        ax.ticklabel_format(useOffset=False, style="plain")
    axes[0].set_ylabel("Northing")
    mo.mpl.interactive(fig)
    return


@app.cell
def _(mo, res, z):
    valid = z.compressed()
    mo.md(
        f"**Pixel size shown:** {res:.2f} m · **valid cells:** {1 - z.mask.mean():.1%} · "
        f"**range:** {valid.min():.2f}–{valid.max():.2f} · **mean:** {valid.mean():.2f}"
    )
    return


if __name__ == "__main__":
    app.run()
