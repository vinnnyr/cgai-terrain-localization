import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import io
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio
    from matplotlib.colors import LightSource
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    from terrain_localization import open_ground as og

    DTM, ORTHO = og.DTM, og.ORTHO
    with rasterio.open(DTM) as _src:
        full = _src.bounds

    def fit(fig, dpi=120):
        """Show a figure scaled to the cell width (interactive mpl output has a fixed
        pixel size and overflows). Zoom with the sliders instead of the toolbar."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        return mo.image(buf, width="100%")

    return (
        DTM,
        LightSource,
        ORTHO,
        Resampling,
        fit,
        from_bounds,
        full,
        json,
        mo,
        np,
        og,
        plt,
        rasterio,
    )


@app.cell
def _(mo):
    mo.md("""
    # Midnight Sun Golf Course: DTM, orthomosaic, open-ground boundary

    **Zoom view** below. Narrow both ranges to zoom; windows are re-read at full
    resolution once they are small enough. The red outlines are the open-ground
    boundary computed further down, and they update when its parameters change.
    """)
    return


@app.cell
def _(full, mo):
    # Ranges are in metres relative to the SW corner of the DTM, so they're easy to read.
    w, h = int(full.right - full.left), int(full.top - full.bottom)
    x = mo.ui.range_slider(0, w, value=[0, w], step=5, label="East (m)", full_width=True)
    y = mo.ui.range_slider(0, h, value=[0, h], step=5, label="North (m)", full_width=True)
    show_ortho = mo.ui.checkbox(value=True, label="Show orthomosaic panel")
    mo.vstack([x, y, show_ortho])
    return show_ortho, x, y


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
def _(ORTHO, Resampling, np, rasterio):
    # Orthomosaic overview at 1 m (the file has no overviews, so this takes ~20 s once).
    # Per-band 2-98% stretch from the overview, reused for zoomed windows so colours match.
    with rasterio.open(ORTHO) as _src:
        _f = 20
        _o = _src.read(
            out_shape=(3, _src.height // _f, _src.width // _f),
            masked=True,
            resampling=Resampling.average,
        ).astype("float32")
        ortho_bounds = _src.bounds
    ortho_stretch = [np.percentile(_o[_i].compressed(), [2, 98]) for _i in range(3)]

    def to_rgb(a):
        """(3, H, W) masked uint16 -> (H, W, 4) float RGBA, transparent where nodata."""
        out = np.zeros(a.shape[1:] + (4,), dtype="float32")
        for i, (lo, hi) in enumerate(ortho_stretch):
            out[..., i] = np.clip((a[i].filled(lo) - lo) / (hi - lo), 0, 1)
        out[..., 3] = ~np.ma.getmaskarray(a).any(axis=0)
        return out

    ortho_overview = to_rgb(_o)
    return ortho_bounds, ortho_overview, to_rgb


@app.cell
def _(ORTHO, extent, from_bounds, ortho_bounds, ortho_overview, rasterio, show_ortho, to_rgb):
    # Ortho for the zoom window: crop the 1 m overview for big windows, read the
    # file at up to 5 cm for windows of 80 m or less on the long side.
    ortho_img, ortho_extent = None, None
    if show_ortho.value:
        _l, _r, _b, _t = extent
        if max(_r - _l, _t - _b) > 80:
            _H, _W = ortho_overview.shape[:2]
            _sx = _W / (ortho_bounds.right - ortho_bounds.left)
            _sy = _H / (ortho_bounds.top - ortho_bounds.bottom)
            _c0, _c1 = int((_l - ortho_bounds.left) * _sx), int((_r - ortho_bounds.left) * _sx)
            _r0, _r1 = int((ortho_bounds.top - _t) * _sy), int((ortho_bounds.top - _b) * _sy)
            ortho_img = ortho_overview[max(_r0, 0) : _r1, max(_c0, 0) : _c1]
        else:
            with rasterio.open(ORTHO) as _src:
                _w = from_bounds(_l, _b, _r, _t, _src.transform).round_offsets().round_lengths()
                _s = max(1, int(max(_w.width, _w.height) // 1600) + 1)
                _a = _src.read(
                    window=_w,
                    masked=True,
                    out_shape=(3, max(1, int(_w.height) // _s), max(1, int(_w.width) // _s)),
                )
            ortho_img = to_rgb(_a.astype("float32"))
        ortho_extent = extent
    return ortho_extent, ortho_img


@app.cell
def _(LightSource, extent, fit, ortho_extent, ortho_img, plt, polys, res, z):
    def _outline(ax):
        for g in polys:
            for ring in (g.exterior, *g.interiors):
                ax.plot(*ring.xy, color="red", lw=1)

    ls = LightSource(azdeg=315, altdeg=35)
    shade = ls.hillshade(z.filled(z.min()), vert_exag=3, dx=res, dy=res)

    n = 3 if ortho_img is not None else 2
    fig, axes = plt.subplots(
        1, n, figsize=(7.5 * n, 6), constrained_layout=True, sharex=True, sharey=True
    )
    im = axes[0].imshow(z, extent=extent, cmap="viridis")
    axes[0].set_title("DTM elevation (ellipsoid height)")
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="m (assumed)")
    axes[1].imshow(shade, extent=extent, cmap="gray")
    axes[1].set_title("Hillshade (3x vertical exaggeration)")
    if ortho_img is not None:
        axes[2].imshow(ortho_img, extent=ortho_extent)
        axes[2].set_title("Orthomosaic")
    for ax in axes:
        _outline(ax)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("Easting (UTM 6N)")
        ax.ticklabel_format(useOffset=False, style="plain")
    axes[0].set_ylabel("Northing")
    fit(fig)
    return


@app.cell
def _(mo, res, z):
    valid = z.compressed()
    mo.md(
        f"**Pixel size shown:** {res:.2f} m · **valid cells:** {1 - z.mask.mean():.1%} · "
        f"**range:** {valid.min():.2f}–{valid.max():.2f} · **mean:** {valid.mean():.2f}"
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Drivable area (open ground)

    Vegetation height = DSM − DTM, block-max reduced to 1 m. Cells below the height
    threshold are open ground. The open ground is clipped to the OpenStreetMap course
    outline. Cart paths and narrow gaps are cut with a morphological opening, small
    holes (bunkers) are filled, and the result is polygonized.

    **Caveat:** mown grass is below lidar resolution, so fairway, rough, greens and
    paths all read ~0 m, so this cannot separate fairway from rough. It doesn't need
    to: a mower drives both, and this is the drivable, lidar-measured area.
    See `notes.txt`, methodology sections 5–6.
    """)
    return


@app.cell
def _(og):
    grid = og.vegetation_height(cell=1.0)
    course = og.fetch_course_boundary(grid)
    return course, grid


@app.cell
def _(mo, og):
    _d = og.Params()
    params_ui = mo.ui.dictionary(
        {
            "max_height": mo.ui.slider(
                0.05, 2.0, step=0.05, value=_d.max_height, label="Max height (m)"
            ),
            "min_width": mo.ui.slider(2, 30, step=1, value=_d.min_width, label="Min width (m)"),
            "fill_holes": mo.ui.slider(
                0, 1000, step=25, value=_d.fill_holes, label="Fill holes < (m²)"
            ),
            "min_area": mo.ui.slider(
                0, 10000, step=250, value=_d.min_area, label="Min polygon area (m²)"
            ),
            "simplify": mo.ui.slider(
                0.0, 3.0, step=0.25, value=_d.simplify, label="Simplify tolerance (m)"
            ),
        }
    )
    params_ui
    return (params_ui,)


@app.cell
def _(course, grid, og, params_ui):
    params = og.Params(**params_ui.value)
    steps = og.open_ground_steps(grid, course, params)
    polys = og.polygonize(steps["filled"], grid, params)
    return params, polys, steps


@app.cell
def _(DTM, LightSource, Resampling, course, fit, grid, np, params, plt, polys, rasterio, steps):
    with rasterio.open(DTM) as _src:
        _z = _src.read(1, masked=True, out_shape=grid.height.shape, resampling=Resampling.average)
    _z = np.ma.masked_invalid(np.where(_z.mask, np.nan, _z.data))
    _shade = LightSource(315, 35).hillshade(_z.filled(_z.min()), vert_exag=3, dx=1, dy=1)
    _ext = grid.extent
    _course_xy = np.array(course["coordinates"][0]).T

    _fig, _axes = plt.subplots(
        2, 3, figsize=(20, 10), constrained_layout=True, sharex=True, sharey=True
    )
    _ax = _axes.ravel()
    _im = _ax[0].imshow(
        np.where(np.isfinite(grid.height), grid.height, np.nan),
        extent=_ext,
        cmap="YlGn",
        vmin=0,
        vmax=15,
    )
    _fig.colorbar(_im, ax=_ax[0], shrink=0.8, label="m")
    _ax[0].set_title("1. Vegetation height (DSM − DTM, 1 m block max)")
    _titles = {
        "open": f"2. Open ground (height < {params.max_height:g} m)",
        "in_course": "3. Clipped to OSM course outline (blue)",
        "opened": f"4. Close 1 m, open {params.min_width:g} m (cuts paths)",
        "filled": f"5. Fill holes < {params.fill_holes:g} m²",
    }
    for _a, (_k, _t) in zip(_ax[1:5], _titles.items(), strict=True):
        _a.imshow(steps[_k], extent=_ext, cmap="Greens", vmin=0, vmax=1.5)
        _a.set_title(_t)
    _ax[5].imshow(_shade, extent=_ext, cmap="gray")
    for _g in polys:
        for _ring in (_g.exterior, *_g.interiors):
            _ax[5].plot(*_ring.xy, color="red", lw=1)
    _ax[5].set_title(f"6. Polygons ≥ {params.min_area:g} m², simplified {params.simplify:g} m")
    for _a in _ax:
        _a.plot(*_course_xy, color="tab:blue", lw=0.8)
        _a.ticklabel_format(useOffset=False, style="plain")
        _a.tick_params(labelsize=7)
    fit(_fig)
    return


@app.cell
def _(mo, polys):
    save = mo.ui.run_button(label="Save as data/derived/midnight_sun/drivable_area.geojson")
    _total = sum(g.area for g in polys)
    mo.vstack(
        [
            mo.md(f"**{len(polys)} polygons, {_total / 1e4:.1f} ha**"),
            mo.ui.table(
                [
                    {
                        "id": i,
                        "area_m2": round(g.area),
                        "holes": len(g.interiors),
                        "vertices": len(g.exterior.coords),
                    }
                    for i, g in enumerate(polys, 1)
                ],
                selection=None,
            ),
            save,
        ]
    )
    return (save,)


@app.cell
def _(grid, json, mo, og, polys, save):
    mo.stop(not save.value)
    _path = og.DERIVED / "drivable_area.geojson"
    _path.parent.mkdir(parents=True, exist_ok=True)
    _path.write_text(json.dumps(og.to_geojson(polys, grid)))
    mo.md(f"Saved {len(polys)} polygons to `{_path}`. Drag it into geojson.io to edit.")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Patch uniqueness (H4 check)

    Each location takes a square patch of the detrended DTM (0.5 m) and computes its
    normalised cross-correlation (NCC) against every shift within the search radius.
    **One sharp peak** means the spot can be localised. **An elongated lobe** ("ridge")
    means one direction can't be pinned down. **A strong secondary peak** means
    aliasing. Only locations whose search region is ≥ 90% drivable are used.

    This is a noiseless self-match, so it measures ambiguity, not accuracy under
    sensor noise. Code: `terrain_localization.terrain_checks`; see `notes.txt`,
    section 10. The drivable mask here uses the default parameters, not the sliders
    above.
    """)
    return


@app.cell
def _():
    from terrain_localization import terrain_checks as tc

    surface = tc.load(0.5)
    return surface, tc


@app.cell
def _(mo):
    uniq_ui = mo.ui.dictionary(
        {
            "detrend": mo.ui.dropdown(["5", "10", "25", "50"], value="25", label="Detrend (m)"),
            "patch": mo.ui.slider(20, 80, step=5, value=50, label="Patch size (m)"),
            "search": mo.ui.slider(5, 30, step=5, value=20, label="Search radius ± (m)"),
            "step": mo.ui.slider(10, 50, step=5, value=25, label="Grid spacing (m)"),
        }
    ).form(submit_button_label="Run uniqueness test")
    uniq_ui
    return (uniq_ui,)


@app.cell
def _(mo, np, surface, tc, uniq_ui):
    # Defaults until the form is submitted, so the section shows results on load.
    _v = uniq_ui.value or {"detrend": 25, "patch": 50, "search": 20, "step": 25}
    u = {k: float(v) for k, v in _v.items()}
    resid = tc.residual(surface, u["detrend"])
    with mo.status.spinner("Correlating patches..."):
        uniq = tc.uniqueness_grid(
            surface, resid, patch_m=u["patch"], search_m=u["search"], step_m=u["step"]
        )
    for _k, _r in enumerate(uniq, 1):
        _r["id"] = _k
        _r["elong"] = _r["major"] / _r["minor"]
    _sec = np.array([r["second"] for r in uniq])
    _mi = np.array([r["minor"] for r in uniq])
    _ma = np.array([r["major"] for r in uniq])
    _el = _ma / _mi
    mo.md(
        f"**{len(uniq)} locations** · no secondary peak **{np.mean(np.isnan(_sec)):.0%}** · "
        f"secondary NCC median {np.nanmedian(_sec):.2f}, max {np.nanmax(_sec):.2f} · "
        f"lobe 1σ {np.median(_mi):.1f} × {np.median(_ma):.1f} m (median) · "
        f"elongation median {np.median(_el):.2f}, ridge (> 3) **{np.mean(_el > 3):.0%}**"
        if uniq
        else "No locations pass the ≥ 90% drivable filter with these settings."
    )
    return resid, u, uniq


@app.cell
def _(mo, uniq):
    uniq_table = mo.ui.table(
        [
            {
                "id": r["id"],
                "E": round(r["e"]),
                "N": round(r["n"]),
                "lobe minor (m)": round(r["minor"], 2),
                "lobe major (m)": round(r["major"], 2),
                "elongation": round(r["elong"], 2),
                "2nd peak": None if r["second"] != r["second"] else round(r["second"], 2),
            }
            for r in uniq
        ],
        selection="single",
        page_size=8,
        label="Select a location to see its patch and NCC surface",
    )
    uniq_table
    return (uniq_table,)


@app.cell
def _(fit, np, plt, surface, uniq, uniq_table):
    _sel = uniq_table.value[0]["id"] if uniq_table.value else None
    _H, _W = surface.mask.shape
    _ext = (
        surface.left,
        surface.left + _W * surface.px,
        surface.top - _H * surface.px,
        surface.top,
    )
    _e = np.array([r["e"] for r in uniq])
    _n = np.array([r["n"] for r in uniq])
    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    for _ax, _val, _lab, _cm, _vr in (
        (
            _axes[0],
            [r["major"] for r in uniq],
            "lobe width, weakest axis (m, 1σ)",
            "viridis",
            (2, 12),
        ),
        (_axes[1], [r["elong"] for r in uniq], "elongation (> 3 = ridge)", "plasma", (1, 4)),
    ):
        _ax.imshow(np.where(surface.mask, 0.3, 1.0), cmap="gray", vmin=0, vmax=1, extent=_ext)
        _sc = _ax.scatter(_e, _n, c=_val, cmap=_cm, vmin=_vr[0], vmax=_vr[1], s=45, ec="k", lw=0.3)
        _fig.colorbar(_sc, ax=_ax, shrink=0.75, label=_lab)
        if _sel is not None:
            _r = uniq[_sel - 1]
            _ax.scatter([_r["e"]], [_r["n"]], s=260, facecolors="none", edgecolors="cyan", lw=2.5)
        _ax.ticklabel_format(useOffset=False, style="plain")
        _ax.tick_params(labelsize=8)
    _axes[0].set_title("Peak sharpness: width along the weakest direction")
    _axes[1].set_title("Direction ambiguity: lobe elongation")
    fit(_fig)
    return


@app.cell
def _(fit, np, plt, resid, surface, tc, u, uniq, uniq_table):
    _P, _S = round(u["patch"] / surface.px), round(u["search"] / surface.px)
    _el = np.array([r["elong"] for r in uniq])
    _ma = np.array([r["major"] for r in uniq])
    _sec = np.array([r["second"] for r in uniq])
    if uniq_table.value:
        _picks = [(f"location {uniq_table.value[0]['id']}", uniq_table.value[0]["id"] - 1)]
    else:
        _picks = [
            ("sharpest", int(np.argmin(_ma))),
            ("median", int(np.argsort(_ma)[len(_ma) // 2])),
            ("most elongated", int(np.argmax(_el))),
            ("highest 2nd peak", int(np.nanargmax(_sec)) if np.isfinite(_sec).any() else 0),
        ]
    _fig, _axes = plt.subplots(
        2,
        len(_picks),
        figsize=(4.5 * max(len(_picks), 2), 8.5),
        squeeze=False,
        constrained_layout=True,
    )
    _half = u["patch"] / 2
    for _k, (_name, _ix) in enumerate(_picks):
        _r = uniq[_ix]
        _patch = resid[_r["i"] : _r["i"] + _P, _r["j"] : _r["j"] + _P]
        _C = tc.ncc_surface(resid, _r["i"], _r["j"], _P, _S)
        _lim = np.percentile(np.abs(_patch), 98)
        _axes[0, _k].imshow(
            _patch, cmap="RdBu_r", vmin=-_lim, vmax=_lim, extent=(-_half, _half, -_half, _half)
        )
        _axes[0, _k].set_title(f"{_name} (id {_r['id']}): patch, ±{_lim:.2f} m", fontsize=10)
        _sx = u["search"]
        _im = _axes[1, _k].imshow(
            _C, cmap="magma", vmin=-0.2, vmax=1, extent=(-_sx, _sx, -_sx, _sx)
        )
        _axes[1, _k].contour(np.flipud(_C), levels=[0.5], colors="c", extent=(-_sx, _sx, -_sx, _sx))
        _second = "none" if np.isnan(_r["second"]) else f"{_r['second']:.2f}"
        _axes[1, _k].set_title(
            f"NCC vs shift: lobe {_r['minor']:.1f}×{_r['major']:.1f} m, 2nd {_second}",
            fontsize=10,
        )
        _axes[1, _k].set_xlabel("shift east (m)")
    for _a in _axes[:, len(_picks) :].ravel():
        _a.axis("off")
    _axes[1, 0].set_ylabel("shift north (m)")
    _fig.colorbar(_im, ax=_axes[1, :], shrink=0.8, label="NCC (cyan = 0.5)")
    fit(_fig)
    return


if __name__ == "__main__":
    app.run()
